"""Terminal questionnaire. Input/output is separate from profile validation."""

import argparse
import json
from pathlib import Path

from .profiles import (
    EXPERIENCE_OPTIONS, STYLE_OPTIONS, TIME_OPTIONS, SKILL_LEVELS,
    LearnerProfile, SkillRating,
)


def _choice(title, options, read, write):
    write('\n' + title)
    for index, (_, label) in enumerate(options, 1):
        write(f'  {index}. {label}')
    while True:
        answer = read('Choose a number: ').strip()
        if answer in {str(index) for index in range(1, len(options) + 1)}:
            return options[int(answer) - 1][0]
        write(f'Please choose a number from 1 to {len(options)}.')


def collect_profile(*, read=input, write=print) -> LearnerProfile:
    """Collect the document's five core questions, optional major, and package size."""
    write('Fordham Course Recommender - learner questionnaire')
    write('\n1. What do you want to learn or be able to do?')
    write('Examples: learn Python; get started with machine learning; build financial models.')
    goal = ''
    while not goal:
        goal = read('Your goal: ').strip()
        if not goal:
            write('Please describe a learning goal.')
    context = _choice('2. Which best describes you?', EXPERIENCE_OPTIONS, read, write)

    write('\n3. How would you rate your relevant skills? (optional)')
    write('Examples: Python, Excel, SQL, Statistics, Finance, Accounting, Machine Learning.')
    write('Pick up to three skills related to your goal. Press Enter to skip.')
    while True:
        answer = read('Skill names, separated by commas: ').strip()
        names = [name.strip() for name in answer.split(',')] if answer else []
        if len(names) <= 3 and all(names) and len({name.casefold() for name in names}) == len(names):
            break
        write('Enter up to three distinct, non-empty skill names, or press Enter to skip.')
    ratings = []
    for name in names:
        level = _choice(f'Your level in {name}:', tuple((level, level.title()) for level in SKILL_LEVELS), read, write)
        ratings.append(SkillRating(name, level))

    style = _choice('4. How would you like to learn?', STYLE_OPTIONS, read, write)
    weekly_time = _choice('5. How much time can you spend learning each week?', TIME_OPTIONS, read, write)
    write('\n6. What is your major? (optional)')
    major = read('Major, or Enter to skip: ').strip()
    write('\nHow many courses would you like in your package?')
    while True:
        answer = read('Number of courses [3-5, default 4]: ').strip() or '4'
        if answer in ('3', '4', '5'):
            break
        write('Please enter 3, 4, or 5.')
    return LearnerProfile(
        goal=goal, background=dict(EXPERIENCE_OPTIONS)[context],
        skills=tuple(ratings), learning_style=style, major=major,
        experience_context=context, weekly_time=weekly_time, course_count=int(answer),
    )


def display_profile(profile: LearnerProfile, *, write=print):
    write('\nYour learner profile')
    write(f'Goal: {profile.goal}')
    write(f'About you: {dict(EXPERIENCE_OPTIONS)[profile.experience_context]}')
    write('Skills: ' + (', '.join(f'{skill.name}: {skill.level}' for skill in profile.skills) or 'Not provided'))
    write(f'Learning style: {dict(STYLE_OPTIONS)[profile.learning_style]}')
    write(f'Weekly time: {dict(TIME_OPTIONS)[profile.weekly_time]}')
    write(f'Major: {profile.major or "Not provided"}')
    write(f'Package size: {profile.course_count} courses')
    if profile.template_direction:
        write(f'Template direction: {profile.template_direction}')
    preferences = profile.preferences()
    difficulty = preferences['difficulty_target']
    style = preferences['learning_style_target']
    write(f'Initial difficulty preference: {difficulty["beginner"]} beginner + {difficulty["intermediate"]} intermediate')
    write(f'Initial style preference: {style["application"]} application + {style["theoretical"]} theoretical')
    write('These are starting preferences. Courses have not been selected yet.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Answer a short questionnaire and review your learner profile. No API key is required.')
    parser.add_argument('--json', action='store_true', help='Print the final profile, accepted outline, or recommended package as JSON.')
    parser.add_argument('--save-profile', type=Path, help='Save the profile as UTF-8 JSON to this file.')
    parser.add_argument('--plan-template', action='store_true', help='Generate, review, revise, and accept an AI template outline.')
    parser.add_argument('--save-plan', type=Path, help='Save the accepted profile and outline together here; requires --plan-template.')
    parser.add_argument('--model', help='Gemini model for --plan-template; defaults to GEMINI_TEMPLATE_MODEL.')
    parser.add_argument('--retrieve-courses', action='store_true', help='After acceptance, retrieve candidates and show the final course package.')
    parser.add_argument('--catalog', default='fordham_course.xlsx', help='Local catalog whose embedding index should be searched.')
    parser.add_argument('--embedding-model', choices=('gemini', 'gemma', 'minilm'), default='gemini')
    parser.add_argument('--top-k', type=int, choices=range(5, 11), default=5, help='Candidates to retrieve per section (5 to 10).')
    parser.add_argument('--save-candidates', type=Path, help='Save the candidate report to a new JSON file; requires --retrieve-courses.')
    parser.add_argument('--show-candidates', action='store_true', help='Also show per-section candidate lists; hidden by default.')
    parser.add_argument('--save-package', type=Path, help='Save the final package or infeasibility result; requires --retrieve-courses.')
    parser.add_argument('--catalog-file', type=Path, help='Source catalog for final verification; defaults to data/<catalog name>.')
    args = parser.parse_args(argv)
    if args.save_plan and not args.plan_template:
        parser.error('--save-plan requires --plan-template.')
    if args.retrieve_courses and not args.plan_template:
        parser.error('--retrieve-courses requires --plan-template; use scripts/search_sections.py for an already accepted plan.')
    if args.save_candidates and not args.retrieve_courses:
        parser.error('--save-candidates requires --retrieve-courses.')
    if (args.show_candidates or args.save_package or args.catalog_file) and not args.retrieve_courses:
        parser.error('--show-candidates, --save-package, and --catalog-file require --retrieve-courses.')
    if args.json and args.show_candidates:
        parser.error('--show-candidates cannot be combined with --json.')
    destinations = [path for path in (args.save_profile, args.save_plan, args.save_candidates, args.save_package) if path]
    for destination in destinations:
        if destination and (destination.exists() or not destination.parent.is_dir()):
            parser.error(f'Choose a new file in an existing directory: {destination}')
    if len({path.resolve() for path in destinations}) != len(destinations):
        parser.error('Output files must use different paths.')
    try:
        profile = collect_profile()
    except (EOFError, KeyboardInterrupt):
        parser.exit(1, '\nQuestionnaire cancelled; no profile was saved.\n')
    if not args.json or args.plan_template:
        display_profile(profile)

    if args.plan_template:
        import os
        from dotenv import load_dotenv
        from google import genai
        from google.genai import errors
        from .template_planner import plan_template
        from .template_review import review_template, save_accepted_plan, available_plan_path

        project_root = Path(__file__).resolve().parents[2]
        for name in ('env_vars.env', '.env'):
            load_dotenv(project_root / name)
        model = args.model or os.getenv('GEMINI_TEMPLATE_MODEL')
        key = os.getenv('GEMINI_API_KEY')
        if not model or not key:
            parser.exit(1, 'Your profile is complete. AI planning needs GEMINI_API_KEY and --model or GEMINI_TEMPLATE_MODEL.\n')
        try:
            with genai.Client(api_key=key) as client:
                accepted = review_template(
                    profile,
                    planner=lambda current: plan_template(
                        current, client=client, model=model, course_count=current.course_count,
                    ),
                    collect_again=collect_profile,
                )
        except (EOFError, KeyboardInterrupt):
            parser.exit(1, '\nReview cancelled; no accepted plan was saved.\n')
        except (ValueError, errors.APIError) as error:
            parser.exit(1, f'Could not prepare a template: {error}\n')
        if accepted is None:
            print('Review cancelled. No accepted plan or profile was saved.')
            return
        profile = accepted.profile
        destination = args.save_plan or available_plan_path(excluded=destinations)
        try:
            save_accepted_plan(accepted, destination)
        except OSError as error:
            parser.exit(1, f'Outline accepted, but could not save the plan: {error}\n')
        print(f'Accepted profile and outline saved to {destination}')
        if args.json and not args.retrieve_courses:
            print(json.dumps(accepted.to_dict(), indent=2, ensure_ascii=False))
    elif args.json:
        print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))

    # In planning mode, persist only the final accepted answers, including edits.
    if args.save_profile:
        try:
            with args.save_profile.open('x', encoding='utf-8') as file:
                json.dump(profile.to_dict(), file, indent=2, ensure_ascii=False)
        except OSError as error:
            parser.exit(1, f'Could not save the profile: {error}\n')
        print(f'Profile saved to {args.save_profile}')

    if args.retrieve_courses:
        from .retrieval_cli import retrieve_from_catalog, finish_recommendation, show_waiting_message

        try:
            show_waiting_message(as_json=args.json)
            report = retrieve_from_catalog(
                accepted, catalog=args.catalog, embedding_model=args.embedding_model,
                model=model, api_key=key, top_k=args.top_k,
                write=print if args.show_candidates else lambda _: None,
            )
            result = finish_recommendation(
                report, show_candidates=args.show_candidates, save_candidates=args.save_candidates,
                save_package_to=args.save_package, catalog_file=args.catalog_file, as_json=args.json,
            )
        except (OSError, ValueError, RuntimeError, errors.APIError) as error:
            parser.exit(1, f'Accepted outline remains saved. Could not prepare a course package: {error}\n')
        except KeyboardInterrupt:
            parser.exit(1, '\nCandidate retrieval cancelled. Your accepted outline remains saved.\n')
        if not result.selected:
            parser.exit(2)
