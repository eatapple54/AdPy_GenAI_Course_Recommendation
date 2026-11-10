"""Validated questionnaire answers and initial preferences, shared by all interfaces."""

import json
from dataclasses import asdict, dataclass
from typing import Literal

from .templates import MIN_COURSES, MAX_COURSES

EXPERIENCE_OPTIONS = (
    ('switching_fields', 'I want to switch into a new field'),
    ('advancing_current_field', 'I want to get better at my current field'),
    ('exploring', "I'm exploring"),
    ('for_class', "I'm learning for a class"),
    ('not_sure', "I'm not sure"),
)
STYLE_OPTIONS = (
    ('hands_on', 'Mostly hands-on: projects, tools, building things'),
    ('mixed', 'A balance of practice and concepts'),
    ('conceptual', 'Mostly concepts: how and why things work'),
)
TIME_OPTIONS = (
    ('less_than_1', 'Less than 1 hour'),
    ('1_to_2', '1 to 2 hours'),
    ('3_to_5', '3 to 5 hours'),
    ('more_than_5', 'More than 5 hours'),
)
SKILL_LEVELS = ('none', 'beginner', 'intermediate', 'advanced')


@dataclass(frozen=True)
class SkillRating:
    name: str
    level: Literal['none', 'beginner', 'intermediate', 'advanced']

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('A skill name is required.')
        if self.level not in SKILL_LEVELS:
            raise ValueError('Unsupported skill level.')
        object.__setattr__(self, 'name', self.name.strip())


@dataclass(frozen=True)
class LearnerProfile:
    goal: str
    background: str = ''
    skills: tuple[SkillRating, ...] = ()
    learning_style: Literal['conceptual', 'hands_on', 'mixed'] = 'mixed'
    major: str = ''
    experience_context: str = 'not_sure'
    weekly_time: str = '1_to_2'
    course_count: int = 4
    template_direction: str = ''

    def __post_init__(self):
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError('A learning goal is required.')
        if any(not isinstance(value, str) for value in (self.background, self.major, self.template_direction)):
            raise ValueError('Background, major, and template direction must be strings.')
        if self.learning_style not in dict(STYLE_OPTIONS):
            raise ValueError('Unsupported learning style.')
        if self.experience_context not in dict(EXPERIENCE_OPTIONS):
            raise ValueError('Unsupported experience context.')
        if self.weekly_time not in dict(TIME_OPTIONS):
            raise ValueError('Unsupported weekly time range.')
        if type(self.course_count) is not int or not MIN_COURSES <= self.course_count <= MAX_COURSES:
            raise ValueError('Choose 3 to 5 courses.')
        if not isinstance(self.skills, tuple) or len(self.skills) > 3 or any(
            not isinstance(skill, SkillRating) for skill in self.skills
        ):
            raise ValueError('Provide up to three structured skill ratings.')
        if len({skill.name.casefold() for skill in self.skills}) != len(self.skills):
            raise ValueError('Skill names must be distinct.')
        object.__setattr__(self, 'goal', self.goal.strip())
        object.__setattr__(self, 'major', self.major.strip())
        object.__setattr__(self, 'template_direction', self.template_direction.strip())

    def preferences(self) -> dict:
        """Initial soft targets; later course-level checks must consider relevant skills."""
        beginner_heavy = self.experience_context == 'switching_fields'
        intermediate_heavy = self.experience_context == 'advancing_current_field'
        basis = 'about_you'
        if self.skills:
            low = sum(skill.level in ('none', 'beginner') for skill in self.skills)
            high = len(self.skills) - low
            beginner_heavy = low > len(self.skills) / 2
            intermediate_heavy = high > len(self.skills) / 2
            basis = 'self_rated_relevant_skills'
        count = self.course_count
        beginner = count - 1 if beginner_heavy else 1 if intermediate_heavy else (count + 1) // 2
        application = count - 1 if self.learning_style == 'hands_on' else (
            1 if self.learning_style == 'conceptual' else (count + 1) // 2
        )
        bounds = {
            'less_than_1': (0, 1, False, False),
            '1_to_2': (1, 2, True, True),
            '3_to_5': (3, 5, True, True),
            'more_than_5': (5, None, False, False),
        }
        low, high, low_inclusive, high_inclusive = bounds[self.weekly_time]
        return {
            'difficulty_target': {'beginner': beginner, 'intermediate': count - beginner},
            'difficulty_basis': basis,
            'learning_style_target': {'application': application, 'theoretical': count - application},
            'weekly_hours': {
                'minimum': low, 'maximum': high,
                'minimum_inclusive': low_inclusive, 'maximum_inclusive': high_inclusive,
            },
            'targets_are_preferences': True,
        }

    def to_dict(self) -> dict:
        return {**json.loads(json.dumps(asdict(self))), 'preferences': self.preferences()}
