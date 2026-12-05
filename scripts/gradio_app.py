"""Browser entry point for the course recommendation chatbot."""

import logging
import os
import re
from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path
from urllib.parse import quote, urlsplit

import gradio as gr
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from google import genai
from google.genai import errors

from adpy_genai_course_recommendation.profiles import (
    EXPERIENCE_OPTIONS, SKILL_LEVELS, STYLE_OPTIONS, TIME_OPTIONS, LearnerProfile, SkillRating,
)
from adpy_genai_course_recommendation.retrieval_cli import finish_recommendation, retrieve_from_catalog
from adpy_genai_course_recommendation.template_planner import plan_template
from adpy_genai_course_recommendation.template_review import AcceptedPlan
from adpy_genai_course_recommendation.templates import MAX_COURSES, MIN_COURSES

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().with_name('gradio_assets')
CATALOG = 'fordham_course.xlsx'
LOGGER = logging.getLogger(__name__)

EXPERIENCE = ('Switching fields', 'Growing in my field', 'Exploring', 'Learning for a class', 'Not sure')
STYLE = ('Hands-on', 'Balanced', 'Concepts')
TIME = ('Less than 1 hour', '1–2 hours', '3–5 hours', 'More than 5 hours')
SKIP = {'skip', 'none', 'no', 'no thanks', 'n/a'}


def choice_prompt(question, choices):
    options = ' · '.join(f'**{i}** {name}' for i, name in enumerate(choices, 1))
    return f'{question}\n\n{options}\n\nReply with a choice or its number.'


QUESTIONS = {
    'goal': 'Hi! What would you like to learn or be able to do?\n\nFor example, “Use Python to analyze financial data.”',
    'experience_context': choice_prompt('Which best describes you?', EXPERIENCE),
    'skills': 'What relevant skills do you already have? You can list up to three with their levels, '
              'such as **Python (beginner), Excel (intermediate)**. Levels are none, beginner, intermediate, '
              'and advanced. Reply **skip** to continue.',
    'learning_style': choice_prompt('How do you prefer to learn?', STYLE),
    'weekly_time': choice_prompt('How much time can you spend on learning each week?', TIME),
    'course_count': f'How many courses would you like? Choose **{MIN_COURSES}–{MAX_COURSES}** or reply **skip** for 4.',
    'major': 'What is your major? This is optional. Reply **skip** to generate your outline.',
}
REVIEW = 'Reply **accept** to find courses, **change goal** to edit your goal, or **change course count** to resize the outline. You can also describe a different focus.'
BACKEND_ERRORS = (errors.APIError, OSError, RuntimeError, ValueError)


@dataclass(frozen=True)
class Conversation:
    step: str = 'goal'
    answers: dict = field(default_factory=dict)
    draft: AcceptedPlan | None = None


def normalize(text):
    return ' '.join(text.casefold().translate(str.maketrans('–—', '--')).strip(' .!?').split())


def read_choice(text, labels, options, aliases=()):
    response = normalize(text)
    for index, ((value, original), label) in enumerate(zip(options, labels), 1):
        if response in {str(index), normalize(label), normalize(original), value}:
            return value
    for alias, index in aliases:
        if response == alias:
            return options[index][0]
    raise ValueError('Choose one of the listed options.')


def read_answer(step, text):
    response = normalize(text)
    if step == 'experience_context':
        return read_choice(text, EXPERIENCE, EXPERIENCE_OPTIONS, (
            ('switching careers', 0), ('improving in my field', 1), ('for a class', 3), ("i don't know", 4),
        ))
    if step == 'learning_style':
        return read_choice(text, STYLE, STYLE_OPTIONS, (
            ('hands on', 0), ('mostly hands on', 0), ('hands-on projects', 0), ('practical', 0),
            ('mixed', 1), ('a mix', 1), ('both', 1), ('mostly concepts', 2), ('theory', 2),
        ))
    if step == 'weekly_time':
        # The existing questionnaire labels also accept “3 to 5 hours”.
        return read_choice(text, TIME, TIME_OPTIONS, (
            ('less than 1', 0), ('under 1 hour', 0), ('1-2', 1), ('1 to 2', 1),
            ('3-5', 2), ('3 to 5', 2), ('more than 5', 3), ('5+', 3),
        ))
    if step == 'course_count':
        if response in SKIP | {'default'}:
            return 4
        match = re.fullmatch(r'(\d+)\s*(?:courses?)?', response)
        if not match or not MIN_COURSES <= int(match[1]) <= MAX_COURSES:
            raise ValueError(f'Enter a number from {MIN_COURSES} to {MAX_COURSES}.')
        return int(match[1])
    if step == 'skills':
        if response in SKIP:
            return ()
        skills = []
        levels = '|'.join(SKILL_LEVELS)
        for item in re.split(r'[,;\n]', text):
            match = re.fullmatch(rf'\s*(.{{1,100}}?)\s*(?:\(\s*({levels})\s*\)|:\s*({levels}))\s*', item, re.I)
            if not match:
                raise ValueError('Use a skill name and level, for example **Python (beginner)**.')
            skills.append(SkillRating(match[1], (match[2] or match[3]).lower()))
        if len(skills) > 3 or len({skill.name.casefold() for skill in skills}) != len(skills):
            raise ValueError('Enter up to three distinct skills.')
        return tuple(skills)
    if step == 'major' and response in SKIP:
        return ''
    return text


def markdown(text):
    return re.sub(r'([\\`*_{}\[\]#~|])', r'\\\1', escape(text, quote=False))


def course_link(url):
    if url:
        try:
            parts = urlsplit(url)
        except ValueError:
            return ''
        if parts.scheme in ('https', 'http') and parts.hostname:
            destination = quote(url, safe=':/?#@!$&*+,;=%-._~')
            return f' · [View course]({destination})'
    return ''


def outline_message(draft):
    outline = draft.plan.template
    topics = [f'{i}. **{markdown(section.title)}** — {markdown(section.objective)}'
              for i, section in enumerate(outline.sections, 1)]
    return '\n\n'.join([f'### {markdown(outline.title)}', markdown(draft.plan.reason), '\n'.join(topics), REVIEW])


def package_message(result):
    if not result.selected:
        gaps = '\n'.join(f'- {markdown(warning)}' for warning in result.warnings)
        return f'I couldn’t find a complete course package for that outline.\n\n{gaps}\n\n{REVIEW}'
    courses = []
    for i, assessment in enumerate(result.selected, 1):
        course = assessment.course
        duration = f'{course.hours:g} hours' if course.hours is not None else 'Duration unavailable'
        details = ' · '.join(filter(None, (course.provider, course.difficulty, duration)))
        courses.append(
            f'**{i}. {markdown(course.course_name)}**\n\n'
            f'{markdown(details)}{course_link(course.course_url)}\n\n{markdown(assessment.reason)}'
        )
    parts = [
        '### Your recommended courses',
        f'{len(courses)} courses verified against the local catalog.',
        *courses,
        f'**Pacing** {markdown(result.pacing.summary)}',
    ]
    if result.warnings:
        parts.append('\n'.join(f'- {markdown(warning)}' for warning in result.warnings))
    return '\n\n'.join([*parts, 'Use **New chat** to plan another learning goal.'])


def advance(session, text, api_key, model):
    step = session.step
    response = normalize(text)
    if step == 'complete':
        return session, 'Your recommendations are above. Choose **New chat** to plan another learning goal.'

    if step == 'review':
        if response in {'accept', 'approve', 'yes', 'looks good', 'find courses', 'accept outline', 'retry'}:
            try:
                report = retrieve_from_catalog(
                    session.draft, catalog=CATALOG, embedding_model='gemini', model=model, api_key=api_key,
                    write=LOGGER.info,
                )
                result = finish_recommendation(report, catalog_file=ROOT / 'data' / CATALOG, write=lambda _: None)
            except BACKEND_ERRORS as error:
                LOGGER.warning('Course recommendation failed (%s)', type(error).__name__)
                return session, 'I couldn’t complete the search. Reply **retry** to try again.'
            return replace(session, step='complete' if result.selected else 'review'), package_message(result)
        if response in ('change goal', 'new goal'):
            return replace(session, step='revise_goal', draft=None), 'What’s your updated learning goal?'
        if response in ('change course count', 'change count'):
            return replace(session, step='revise_count', draft=None), QUESTIONS['course_count']
        if response in {'no', 'revise', 'change', 'edit'}:
            return session, REVIEW
        session = replace(session, answers={**session.answers, 'template_direction': text}, draft=None)
    elif step != 'generate':
        question = {'revise_goal': 'goal', 'revise_count': 'course_count'}.get(step, step)
        try:
            value = read_answer(question, text)
        except ValueError as error:
            return session, f'{error}\n\n{QUESTIONS[question]}'
        answers = {**session.answers, question: value}
        if step == 'revise_goal':
            answers.pop('template_direction', None)
        session = replace(session, answers=answers)
        if step == question and step != 'major':
            steps = list(QUESTIONS)
            next_step = steps[steps.index(step) + 1]
            return replace(session, step=next_step), QUESTIONS[next_step]
    elif response != 'retry':
        return session, 'Reply **retry** to generate the outline, or choose **New chat** to start over.'

    session = replace(session, step='generate')
    if not api_key or not model:
        return session, 'Outline generation is unavailable. Set `GEMINI_API_KEY` and `GEMINI_TEMPLATE_MODEL`, then restart the app.'
    try:
        profile = LearnerProfile(
            **session.answers, background=dict(EXPERIENCE_OPTIONS)[session.answers['experience_context']],
        )
        with genai.Client(api_key=api_key) as client:
            plan = plan_template(profile, client=client, model=model, course_count=profile.course_count)
        draft = AcceptedPlan(profile, plan)
    except BACKEND_ERRORS as error:
        LOGGER.warning('Outline generation failed (%s)', type(error).__name__)
        return session, 'I couldn’t generate an outline. Reply **retry** to try again.'
    return replace(session, step='review', draft=draft), outline_message(draft)


def build_interface(api_key, model):
    def new_chat():
        return [{'role': 'assistant', 'content': QUESTIONS['goal']}], Conversation(), gr.update(value='', autofocus=True)

    def respond(text, history, session):
        text = text.strip()
        if not text:
            yield history, session, gr.update(value='', autofocus=True)
            return
        history = [*history, {'role': 'user', 'content': markdown(text)}]
        yield history, session, gr.update(value='', interactive=False)
        session, reply = advance(session, text, api_key, model)
        yield [*history, {'role': 'assistant', 'content': reply}], session, gr.update(
            value='', interactive=True, autofocus=True,
        )

    with gr.Blocks(title='Fordham Course Recommender', analytics_enabled=False) as demo:
        gr.HTML(
            '<header class="fordham-masthead"><div>'
            '<img src="/fordham-wordmark.svg" alt="Fordham University" width="250" height="67">'
            '</div></header>', elem_id='fordham-brand',
        )
        with gr.Column(elem_id='chat-shell'):
            with gr.Row(elem_id='chat-heading'):
                gr.HTML(
                    '<h1>Course Recommender</h1>'
                    '<p>Build a learning plan and find courses that fit your goals.</p>',
                    elem_id='chat-title',
                )
                reset = gr.Button('New chat', elem_id='new-chat', size='sm', scale=0, min_width=96)
            chat = gr.Chatbot(
                value=new_chat()[0], label='Course recommendation chat', show_label=False,
                elem_id='conversation', layout='bubble', height='clamp(340px, 52dvh, 680px)',
                buttons=[], feedback_options=None, allow_tags=False, latex_delimiters=[],
                group_consecutive_messages=False,
            )
            state = gr.State(Conversation())
            with gr.Row(elem_id='composer'):
                message = gr.Textbox(
                    label='Message', show_label=False, placeholder='Type your message…',
                    max_length=2000, lines=1, max_lines=4, scale=1, min_width=0, autofocus=True, container=False,
                )
                send = gr.Button('Send', variant='primary', scale=0, min_width=76)
            outputs = [chat, state, message]
            gr.on([message.submit, send.click], respond, [message, chat, state], outputs,
                  api_visibility='private', concurrency_id='chat', show_progress='minimal')
            reset.click(new_chat, outputs=outputs, concurrency_id='chat', api_visibility='private')
    return demo.queue(max_size=16)


def main():
    for filename in ('env_vars.env', '.env'):
        load_dotenv(ROOT / filename)

    host = os.getenv('GRADIO_SERVER_NAME', '127.0.0.1')
    port = int(os.getenv('PORT') or os.getenv('GRADIO_SERVER_PORT', '7860'))
    username = os.getenv('GRADIO_AUTH_USERNAME')
    password = os.getenv('GRADIO_AUTH_PASSWORD')
    if (username or password or host not in ('127.0.0.1', 'localhost', '::1')) and not (username and password):
        raise SystemExit('Set both GRADIO_AUTH_USERNAME and GRADIO_AUTH_PASSWORD before exposing Gradio.')
    auth = (username, password) if username and password else None

    server = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @server.get('/healthz')
    def health():
        return {'status': 'ok'}

    @server.get('/fordham-wordmark.svg')
    def logo():
        return FileResponse(ASSETS / 'fordham-wordmark.svg', media_type='image/svg+xml')

    demo = build_interface(os.getenv('GEMINI_API_KEY'), os.getenv('GEMINI_TEMPLATE_MODEL'))
    app = gr.mount_gradio_app(
        server, demo, path='/', auth=auth, show_error=False, css_paths=ASSETS / 'chat.css',
        footer_links=[], run_history=False,
        blocked_paths=[str(ROOT / name) for name in ('.env', 'env_vars.env', '.git', 'data')],
    )
    uvicorn.run(app, host=host, port=port)


if __name__ == '__main__':
    main()
