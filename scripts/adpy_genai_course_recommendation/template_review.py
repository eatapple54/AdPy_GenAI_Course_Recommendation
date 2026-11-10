"""Review proposed outlines and serialize accepted plans for later retrieval.

The planner is injected. This module does not create an API client or select
courses, and its data objects can also be used by a future web interface.
"""

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from .profiles import LearnerProfile
from .templates import ADDITIONAL_TEMPLATES

if TYPE_CHECKING:
    from .template_planner import TemplatePlan


@dataclass(frozen=True)
class AcceptedPlan:
    profile: LearnerProfile
    plan: 'TemplatePlan'

    def __post_init__(self):
        if len(self.plan.template.sections) != self.profile.course_count:
            raise ValueError('The outline section count must match the requested course count.')

    def to_dict(self) -> dict:
        return {
            'schema_version': 1,
            'status': 'accepted_outline_pending_catalog_retrieval',
            'course_source': 'local_catalog_only',
            'profile': self.profile.to_dict(),
            'plan': self.plan.to_dict(),
        }


def display_template(profile: LearnerProfile, plan: 'TemplatePlan', *, write=print):
    origins = {'existing': 'Existing template', 'adapted': 'Adapted template', 'web_generated': 'Custom template based on web research'}
    write('\nProposed learning topics (not course names): ' + plan.template.title)
    write(f'Goal: {profile.goal}')
    write(f'Direction: {profile.template_direction or "Chosen from your goal and profile"}')
    write(f'Courses to select from your catalog: {len(plan.template.sections)}, one per topic')
    write(f'Template type: {origins.get(plan.origin, plan.origin)}')
    write(f'Why this outline: {plan.reason}')
    write(f'Learning outcome: {plan.template.goal}')
    write('Assumed prerequisites: ' + ('; '.join(plan.template.prerequisites) or 'None listed'))
    for number, section in enumerate(plan.template.sections, 1):
        write(f'\n  Topic {number}: {section.title}')
        write(f'     Objective: {section.objective}')
        write(f'     Preferred difficulty: {section.preferred_difficulty.title()}')
        write(f'     Learning style: {section.learning_style.replace("_", " ")}')
    if plan.template.source_urls:
        write('\nOutline reference links are saved as provenance only; they are not recommended courses.')
    write('\nThis is an outline. Catalog coverage and course suitability have not been checked yet.')
    write('No courses have been selected. After acceptance, retrieval searches only your catalog for actual course names.')


def review_template(
    profile: LearnerProfile, *, planner: Callable, read=input, write=print,
    collect_again: Callable | None = None,
) -> AcceptedPlan | None:
    """Plan, display, and revise until accepted or cancelled; never save a draft."""
    plan = planner(profile)
    while True:
        # Validate every proposal, including responses supplied by a different planner.
        accepted = AcceptedPlan(profile, plan)
        display_template(profile, plan, write=write)
        write('\n1. Accept this outline')
        write('2. Change my goal')
        write('3. Change the number of courses')
        write('4. Change the template direction')
        write('5. Revise all questionnaire answers')
        write('6. Cancel without accepting')
        action = read('Choose a number: ').strip()
        if action == '1':
            return accepted
        if action == '6':
            return None
        updated = profile
        if action == '2':
            goal = read('New learning goal: ').strip()
            if not goal:
                write('Please enter a non-empty goal.')
                continue
            # A new subject should not inherit a direction chosen for the old goal.
            updated = replace(profile, goal=goal, template_direction='')
            write('Your skill ratings are unchanged. Use option 5 if they no longer fit your goal.')
        elif action == '3':
            count = read('Number of courses [3-5]: ').strip()
            if count not in ('3', '4', '5'):
                write('Please enter 3, 4, or 5.')
                continue
            updated = replace(profile, course_count=int(count))
        elif action == '4':
            write('Available directions: ' + '; '.join(template.title for template in ADDITIONAL_TEMPLATES))
            write('Describe one of these directions or a different focus, such as AI for finance.')
            direction = read('Preferred direction (Enter to let AI choose): ').strip()
            updated = replace(profile, template_direction=direction)
        elif action == '5':
            if collect_again is None:
                raise ValueError('A questionnaire callback is required to revise all answers.')
            updated = collect_again(read=read, write=write)
        else:
            write('Please choose a number from 1 to 6.')
            continue
        if updated == profile:
            write('Your answers are unchanged; keeping the current outline.')
            continue
        # Assign together only after generation succeeds, keeping drafts consistent.
        new_plan = planner(updated)
        profile, plan = updated, new_plan


def save_accepted_plan(accepted: AcceptedPlan, destination: Path) -> None:
    """Save one accepted profile/outline pair, preserving any existing file."""
    payload = {
        **accepted.to_dict(),
        'accepted_at': datetime.now(timezone.utc).isoformat(),
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    with Path(destination).open('x', encoding='utf-8') as file:
        file.write(serialized + '\n')


def available_plan_path(directory: Path = Path('.'), *, excluded=()) -> Path:
    """Choose a default name without replacing a previously accepted plan."""
    path = directory / 'accepted_plan.json'
    index = 1
    reserved = {Path(item).resolve() for item in excluded}
    while path.exists() or path.resolve() in reserved:
        path = directory / f'accepted_plan_{index}.json'
        index += 1
    return path


def load_accepted_plan(source: Path) -> AcceptedPlan:
    """Restore and validate an accepted bundle; recompute derived preferences."""
    return accepted_plan_from_dict(json.loads(Path(source).read_text(encoding='utf-8')))


def accepted_plan_from_dict(payload: dict) -> AcceptedPlan:
    """Validate an accepted bundle embedded in another saved artifact."""
    from .profiles import SkillRating
    from .template_planner import TemplatePlan, _parse_template

    try:
        if type(payload.get('schema_version')) is not int or payload['schema_version'] != 1:
            raise ValueError('Unsupported accepted-plan schema version.')
        if payload.get('status') != 'accepted_outline_pending_catalog_retrieval' or payload.get('course_source') != 'local_catalog_only':
            raise ValueError('Input must be an accepted outline restricted to the local catalog.')
        raw_profile = dict(payload['profile'])
        raw_profile.pop('preferences', None)
        if not isinstance(raw_profile.get('skills'), list):
            raise ValueError('Saved skills must be a list.')
        raw_profile['skills'] = tuple(SkillRating(**skill) for skill in raw_profile['skills'])
        profile = LearnerProfile(**raw_profile)
        raw_plan = payload['plan']
        if raw_plan['origin'] not in ('existing', 'adapted', 'web_generated') or not isinstance(raw_plan['reason'], str) or not raw_plan['reason'].strip():
            raise ValueError('Invalid saved template origin or explanation.')
        raw_template = dict(raw_plan['template'])
        sources = raw_template.pop('source_urls')
        if not isinstance(sources, list) or any(not isinstance(url, str) for url in sources):
            raise ValueError('Invalid template reference links.')
        template = _parse_template(raw_template, profile.course_count, tuple(sources))
        return AcceptedPlan(profile, TemplatePlan(
            template, raw_plan['origin'], raw_plan['reason'], raw_plan.get('grounding_metadata'),
        ))
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Invalid accepted profile/template file.') from error
