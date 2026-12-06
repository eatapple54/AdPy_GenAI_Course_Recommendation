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


GOAL_EXAMPLES = ('Use Python to analyze business data', 'Learn SQL for data analytics', 'Automate work with AI tools')
MAX_QUICK_REPLIES = 5
SLOW_STEPS = {'major', 'review', 'generate', 'revise_goal', 'revise_count'}  # steps that call Gemini


def choice_prompt(question, choices):
    options = ' · '.join(f'**{i}** {name}' for i, name in enumerate(choices, 1))
    return f'{question}\n\n{options}\n\nTap an option below or type its number.'


QUESTIONS = {
    'goal': 'Hi! What would you like to learn or be able to do?\n\n'
            'Type your own goal, or tap an example below.',
    'experience_context': choice_prompt('Which best describes you?', EXPERIENCE),
    'skills': 'Which relevant skills do you already have? Type up to three, separated by commas, '
              'for example **Python, Excel, SQL**. I’ll ask your level for each one next.\n\n'
              'No relevant skills yet? Tap **Skip**.',
    'learning_style': choice_prompt('How do you prefer to learn?', STYLE),
    'weekly_time': choice_prompt('How much time can you spend on learning each week?', TIME),
    'course_count': f'How many courses would you like? Choose **{MIN_COURSES}–{MAX_COURSES}**, or tap **Skip** for 4.',
    'major': 'What is your major? This is optional. Tap **Skip** to generate your outline.',
}
REVIEW = 'Tap **Accept** to find courses, **Change goal** to edit your goal, or **Change course count** to resize the outline. You can also type a different focus.'
BACKEND_ERRORS = (errors.APIError, OSError, RuntimeError, ValueError)


@dataclass(frozen=True)
class Conversation:
    step: str = 'goal'
    answers: dict = field(default_factory=dict)
    draft: AcceptedPlan | None = None
    result: object | None = None
    pending_skills: tuple = ()  # skill names still waiting for a level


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
    if step == 'major' and response in SKIP:
        return ''
    return text


LEVEL_LABELS = tuple(level.title() for level in SKILL_LEVELS)
LEVEL_HELP = ('**Beginner**: you know the basics · **Intermediate**: you use it comfortably · '
              '**Advanced**: you could teach it')


def parse_skills(text):
    """Split a skills answer into rated skills and names that still need a level.

    Accepts plain names (“Python, Excel”) or names with levels
    (“Python beginner”, “Python: beginner”, “Python (beginner)”).
    """
    levels = '|'.join(SKILL_LEVELS)
    pattern = rf'\s*(.{{1,100}}?)\s*(?:\(\s*({levels})\s*\)|[:\-–]?\s+({levels})|:\s*({levels}))\s*'
    rated, unrated = [], []
    for item in re.split(r'[,;\n]|\s+and\s+|\s*&\s*', text):
        item = item.strip()
        if not item:
            continue
        match = re.fullmatch(pattern, item, re.I)
        if match:
            rated.append(SkillRating(match[1], (match[2] or match[3] or match[4]).lower()))
        elif len(item) > 100:
            raise ValueError('Please keep each skill name short, for example **Python**.')
        else:
            unrated.append(item)
    names = [skill.name for skill in rated] + unrated
    if not names:
        raise ValueError('Type at least one skill, or tap **Skip**.')
    if len(names) > 3:
        raise ValueError('Please list **up to three** skills, separated by commas.')
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError('Each skill should only be listed once.')
    return tuple(rated), tuple(unrated)


def read_level(text):
    response = normalize(text)
    for index, level in enumerate(SKILL_LEVELS, 1):
        if response in {level, str(index)}:
            return level
    raise ValueError('Choose **None**, **Beginner**, **Intermediate**, or **Advanced**.')


def level_question(session):
    name = session.pending_skills[0]
    rated = len(session.answers.get('skills', ()))
    total = rated + len(session.pending_skills)
    counter = f' ({rated + 1} of {total})' if total > 1 else ''
    hint = f'\n\n{LEVEL_HELP}' if rated == 0 else ''
    return f'What’s your level in **{markdown(name)}**?{counter}{hint}'


def next_question(session, step):
    """Move from `step` to the following questionnaire step."""
    steps = list(QUESTIONS)
    next_step = steps[steps.index(step) + 1]
    return replace(session, step=next_step), QUESTIONS[next_step]


def advance_skills(session, text):
    """Handle the skills question and the per-skill level follow-ups."""
    if session.step == 'skills':
        if normalize(text) in SKIP:
            return next_question(replace(session, answers={**session.answers, 'skills': ()}), 'skills')
        try:
            rated, unrated = parse_skills(text)
        except ValueError as error:
            return session, str(error)
        session = replace(session, answers={**session.answers, 'skills': rated}, pending_skills=unrated)
    else:
        try:
            level = read_level(text)
        except ValueError as error:
            return session, f'{error}\n\n{level_question(session)}'
        name, *rest = session.pending_skills
        skills = (*session.answers.get('skills', ()), SkillRating(name, level))
        session = replace(session, answers={**session.answers, 'skills': skills}, pending_skills=tuple(rest))
    if session.pending_skills:
        return replace(session, step='skill_level'), level_question(session)
    return next_question(replace(session, pending_skills=()), 'skills')


def markdown(text):
    return re.sub(r'([\\`*_{}\[\]#~|])', r'\\\1', escape(text, quote=False))


def safe_url(url):
    if url:
        try:
            parts = urlsplit(url)
        except ValueError:
            return ''
        if parts.scheme in ('https', 'http') and parts.hostname:
            return quote(url, safe=':/?#@!$&*+,;=%-._~')
    return ''


def course_link(url):
    destination = safe_url(url)
    return f' · [View course]({destination})' if destination else ''


def format_hours(hours):
    if hours is None:
        return 'Duration unknown'
    minutes = round(hours * 60)
    if minutes < 60:
        return f'{minutes} min'
    whole_hours, extra_minutes = divmod(minutes, 60)
    return f'{whole_hours} hr {extra_minutes} min' if extra_minutes else f'{whole_hours} hr'


def course_details(course):
    difficulty = course.difficulty.title() if course.difficulty else None
    return ' · '.join(filter(None, (course.provider, difficulty, format_hours(course.hours))))


def outline_message(draft):
    # The planner's reason explains its internal template choice, so it is not shown to learners.
    outline = draft.plan.template
    topics = [f'{i}. **{markdown(section.title)}** — {markdown(section.objective)}'
              for i, section in enumerate(outline.sections, 1)]
    return '\n\n'.join([
        f'### {markdown(outline.title)}', 'Here’s a learning outline based on your answers:', '\n'.join(topics), REVIEW,
    ])


def package_message(result):
    if not result.selected:
        gaps = '\n'.join(f'- {markdown(warning)}' for warning in result.warnings)
        return f'I couldn’t find a complete course package for that outline.\n\n{gaps}\n\n{REVIEW}'
    courses = [
        f'{i}. **{markdown(a.course.course_name)}** — {markdown(course_details(a.course))}{course_link(a.course.course_url)}'
        for i, a in enumerate(result.selected, 1)
    ]
    parts = [
        '### Your recommended courses',
        f'I found {len(courses)} courses that fit your plan, all verified against the course catalog:',
        '\n'.join(courses),
        f'**Pacing:** {markdown(result.pacing.summary)}',
        'Why each course was picked, plus a few notes, are in the **Your plan** panel. '
        'Use **New chat** to plan another learning goal.',
    ]
    return '\n\n'.join(parts)


def option_label(value, options, labels):
    for (key, _), label in zip(options, labels):
        if key == value:
            return label
    return value


def panel_html(session):
    """Render the “Your plan” side panel: profile so far, outline, and course cards."""
    answers = session.answers
    skills = answers.get('skills')
    profile_rows = [
        ('Goal', answers.get('goal')),
        ('About you', answers.get('experience_context') and option_label(
            answers['experience_context'], EXPERIENCE_OPTIONS, EXPERIENCE)),
        ('Skills', None if skills is None else (
            ', '.join([*(f'{s.name} ({s.level})' for s in skills), *(f'{name} (…)' for name in session.pending_skills)])
            or 'Skipped')),
        ('Learning style', answers.get('learning_style') and option_label(
            answers['learning_style'], STYLE_OPTIONS, STYLE)),
        ('Weekly time', answers.get('weekly_time') and option_label(
            answers['weekly_time'], TIME_OPTIONS, TIME)),
        ('Courses', answers.get('course_count') and f"{answers['course_count']} courses"),
        ('Major', None if 'major' not in answers else (answers['major'] or 'Skipped')),
    ]
    rows = ''.join(
        f'<div class="profile-row{"" if value else " pending"}"><dt>{label}</dt>'
        f'<dd>{escape(str(value)) if value else "—"}</dd></div>'
        for label, value in profile_rows
    )
    done = sum(bool(value) for _, value in profile_rows)
    # The profile collapses once an outline exists, so the outline and courses get the space.
    is_open = '' if session.draft is not None else ' open'
    blocks = [
        f'<details class="plan-card"{is_open}><summary><div class="plan-card-head"><h3>Your profile</h3>'
        f'<span class="badge">{done}/{len(profile_rows)}</span></div></summary>'
        f'<dl class="profile">{rows}</dl></details>'
    ]

    if session.draft is not None:
        outline = session.draft.plan.template
        items = ''.join(
            f'<li><strong>{escape(section.title)}</strong><span>{escape(section.objective)}</span></li>'
            for section in outline.sections
        )
        blocks.append(
            f'<section class="plan-card"><div class="plan-card-head"><h3>Outline</h3></div>'
            f'<p class="outline-title">{escape(outline.title)}</p><ol class="outline">{items}</ol></section>'
        )

    result = session.result
    if result is not None and result.selected:
        cards = []
        for i, assessment in enumerate(result.selected, 1):
            course = assessment.course
            url = safe_url(course.course_url)
            link = (f'<a class="course-link" href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
                    'View course ↗</a>') if url else ''
            cards.append(
                f'<article class="course-card"><span class="course-num">{i}</span><div>'
                f'<h4>{escape(course.course_name)}</h4><p class="course-meta">{escape(course_details(course))}</p>'
                f'<p class="course-reason">{escape(assessment.reason)}</p>{link}</div></article>'
            )
        notes = ''
        if result.warnings:
            items = ''.join(f'<li>{escape(warning)}</li>' for warning in result.warnings)
            notes = f'<details class="notes"><summary>Notes ({len(result.warnings)})</summary><ul>{items}</ul></details>'
        blocks.append(
            f'<section class="plan-card"><div class="plan-card-head"><h3>Recommended courses</h3></div>'
            f'{"".join(cards)}<p class="pacing"><strong>Pacing</strong> {escape(result.pacing.summary)}</p>'
            f'{notes}</section>'
        )
    elif session.draft is None and not answers:
        blocks.append('<p class="panel-hint">Your answers, learning outline, and course picks will appear here as you chat.</p>')
    return f'<div class="plan">{"".join(blocks)}</div>'


LOADING_ICON = '<span class="loading-icon" aria-hidden="true">⏳</span>'
LOADING_DOTS = '<span class="loading-dots" aria-hidden="true"><span>.</span><span>.</span><span>.</span></span>'


def loading_message(session, text):
    """Animated text shown in the chat while Gemini is working."""
    response = normalize(text)
    if session.step == 'review':
        if response in {'accept', 'approve', 'yes', 'looks good', 'find courses', 'accept outline', 'retry'}:
            label = 'Searching the course catalog for your best matches'
        elif response in {'change goal', 'new goal', 'change course count', 'change count', 'no', 'revise', 'change', 'edit'}:
            return None
        else:
            label = 'Updating your learning outline'
    elif session.step in ('major', 'generate', 'revise_goal', 'revise_count'):
        label = 'Building your learning outline'
    else:
        return None
    return (f'<span class="loading">{LOADING_ICON}<em>{label}</em>{LOADING_DOTS}</span>'
            '<span class="loading-note">This can take up to a minute.</span>')


def quick_replies(session):
    """Suggested replies shown as buttons under the chat for the current step."""
    return {
        'goal': GOAL_EXAMPLES,
        'experience_context': EXPERIENCE,
        'skills': ('Skip',),
        'skill_level': LEVEL_LABELS,
        'learning_style': STYLE,
        'weekly_time': TIME,
        'course_count': tuple(f'{n} courses' for n in range(MIN_COURSES, MAX_COURSES + 1)),
        'revise_count': tuple(f'{n} courses' for n in range(MIN_COURSES, MAX_COURSES + 1)),
        'major': ('Skip',),
        'generate': ('Retry',),
        'review': ('Accept', 'Change goal', 'Change course count'),
    }.get(session.step, ())[:MAX_QUICK_REPLIES]


def advance(session, text, api_key, model):
    step = session.step
    response = normalize(text)
    if step == 'complete':
        return session, 'Your recommendations are above. Choose **New chat** to plan another learning goal.'
    if step in ('skills', 'skill_level'):
        return advance_skills(session, text)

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
            return (replace(session, step='complete' if result.selected else 'review', result=result),
                    package_message(result))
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
            # The skills error already explains the format, so the long question isn't repeated.
            return session, f'{error}\n\n{QUESTIONS[question]}'
        answers = {**session.answers, question: value}
        if step == 'revise_goal':
            answers.pop('template_direction', None)
        session = replace(session, answers=answers)
        if step == question and step != 'major':
            return next_question(session, step)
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
    welcome = [{'role': 'assistant', 'content': QUESTIONS['goal']}]

    def chip_updates(session, visible=True):
        labels = quick_replies(session) if visible else ()
        return [gr.update(value=labels[i], visible=True) if i < len(labels) else gr.update(visible=False)
                for i in range(MAX_QUICK_REPLIES)]

    def new_chat():
        session = Conversation()
        return (welcome, session, gr.update(value='', interactive=True, autofocus=True),
                panel_html(session), *chip_updates(session))

    def respond(text, history, session, from_button=False):
        text = text.strip()
        box = gr.update(interactive=True) if from_button else gr.update(value='', interactive=True, autofocus=True)
        if not text:
            yield history, session, box, panel_html(session), *chip_updates(session)
            return
        history = [*history, {'role': 'user', 'content': markdown(text)}]
        waiting = gr.update(interactive=False) if from_button else gr.update(value='', interactive=False)
        loading = loading_message(session, text)
        pending = [*history, {'role': 'assistant', 'content': loading}] if loading else history
        yield pending, session, waiting, panel_html(session), *chip_updates(session, visible=False)
        session, reply = advance(session, text, api_key, model)
        yield ([*history, {'role': 'assistant', 'content': reply}], session, box, panel_html(session),
               *chip_updates(session))

    def respond_to_button(text, history, session):
        yield from respond(text, history, session, from_button=True)

    with gr.Blocks(title='Fordham Course Recommender', analytics_enabled=False) as demo:
        gr.HTML(
            '<header class="fordham-masthead"><div>'
            '<img src="/fordham-wordmark.svg" alt="Fordham University" width="250" height="67">'
            '<span class="app-divider" aria-hidden="true"></span>'
            '<div class="app-name"><h1>Course Recommender</h1>'
            '<p>Build a learning plan and find courses that fit your goals.</p></div>'
            '</div></header>', elem_id='fordham-brand',
        )
        with gr.Row(elem_id='workspace', equal_height=False):
            with gr.Column(scale=3, min_width=340, elem_id='chat-column'):
                chat = gr.Chatbot(
                    value=welcome, label='Course recommendation chat', show_label=False,
                    elem_id='conversation', layout='bubble', height='max(380px, calc(100dvh - 255px))',
                    buttons=[], feedback_options=None, allow_tags=False, latex_delimiters=[],
                    group_consecutive_messages=False,
                )
                with gr.Row(elem_id='quick-replies'):
                    chips = [
                        gr.Button(label, size='sm', scale=0, min_width=0, elem_classes='chip')
                        for label in GOAL_EXAMPLES
                    ]
                    chips += [
                        gr.Button('', size='sm', scale=0, min_width=0, elem_classes='chip', visible=False)
                        for _ in range(MAX_QUICK_REPLIES - len(chips))
                    ]
                with gr.Row(elem_id='composer'):
                    message = gr.Textbox(
                        label='Message', show_label=False, placeholder='Type your message…',
                        max_length=2000, lines=1, max_lines=4, scale=1, min_width=0, autofocus=True,
                        container=False,
                    )
                    send = gr.Button('Send', variant='primary', scale=0, min_width=76)
            with gr.Column(scale=2, min_width=300, elem_id='plan-column'):
                with gr.Row(elem_id='plan-heading'):
                    gr.HTML('<h2>Your plan</h2>', elem_id='plan-title')
                    reset = gr.Button('New chat', elem_id='new-chat', size='sm', scale=0, min_width=96)
                panel = gr.HTML(panel_html(Conversation()), elem_id='plan-panel')
        state = gr.State(Conversation())

        outputs = [chat, state, message, panel, *chips]
        options = dict(api_visibility='private', concurrency_id='chat', show_progress='minimal',
                       show_progress_on=[chat])
        gr.on([message.submit, send.click], respond, [message, chat, state], outputs, **options)
        for chip in chips:
            chip.click(respond_to_button, [chip, chat, state], outputs, **options)
        reset.click(new_chat, outputs=outputs, **options)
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
