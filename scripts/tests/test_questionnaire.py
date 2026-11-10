import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.adpy_genai_course_recommendation.profiles import LearnerProfile, SkillRating
from scripts.adpy_genai_course_recommendation.questionnaire import collect_profile


class QuestionnaireTests(unittest.TestCase):
    def test_collects_all_answers_with_structured_skill_levels(self):
        answers = iter(['Learn AI for finance', '1', 'Python, Excel', '1', '3', '1', '3', 'Finance', '5'])
        profile = collect_profile(read=lambda _: next(answers), write=lambda _: None)
        self.assertEqual(profile.goal, 'Learn AI for finance')
        self.assertEqual(profile.experience_context, 'switching_fields')
        self.assertEqual(profile.skills, (SkillRating('Python', 'none'), SkillRating('Excel', 'intermediate')))
        self.assertEqual(profile.learning_style, 'hands_on')
        self.assertEqual(profile.weekly_time, '3_to_5')
        self.assertEqual(profile.major, 'Finance')
        self.assertEqual(profile.course_count, 5)

    def test_optional_fields_and_invalid_answers(self):
        messages = []
        answers = iter(['', 'Learn Python', '9', '5', 'Python, python', 'a,b,c,d', '',
                        'no', '2', '0', '2', '', '6', ''])
        profile = collect_profile(read=lambda _: next(answers), write=messages.append)
        self.assertEqual(profile.skills, ())
        self.assertEqual(profile.major, '')
        self.assertEqual(profile.course_count, 4)
        self.assertTrue(any('learning goal' in message for message in messages))
        self.assertTrue(any('distinct' in message for message in messages))

    def test_background_fallback_and_skill_override(self):
        switching = LearnerProfile('Learn AI', experience_context='switching_fields')
        advancing = LearnerProfile('Learn AI', experience_context='advancing_current_field')
        self.assertEqual(switching.preferences()['difficulty_target'], {'beginner': 3, 'intermediate': 1})
        self.assertEqual(advancing.preferences()['difficulty_target'], {'beginner': 1, 'intermediate': 3})
        skilled = LearnerProfile('Learn AI', experience_context='switching_fields', skills=(SkillRating('Python', 'advanced'),))
        self.assertEqual(skilled.preferences()['difficulty_target'], {'beginner': 1, 'intermediate': 3})
        self.assertEqual(skilled.preferences()['difficulty_basis'], 'self_rated_relevant_skills')

    def test_targets_scale_to_requested_package_size(self):
        for count in (3, 4, 5):
            for style in ('hands_on', 'mixed', 'conceptual'):
                with self.subTest(count=count, style=style):
                    preferences = LearnerProfile('Learn AI', course_count=count, learning_style=style).preferences()
                    self.assertEqual(sum(preferences['difficulty_target'].values()), count)
                    self.assertEqual(sum(preferences['learning_style_target'].values()), count)

    def test_invalid_profiles_cannot_bypass_terminal_validation(self):
        invalid = (
            {'goal': ' '}, {'course_count': 2}, {'course_count': 6}, {'course_count': True},
            {'weekly_time': 'unknown'}, {'experience_context': 'unknown'},
            {'skills': (SkillRating('Python', 'beginner'), SkillRating('python', 'advanced'))},
            {'skills': tuple(SkillRating(name, 'beginner') for name in ('a', 'b', 'c', 'd'))},
        )
        for fields in invalid:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                LearnerProfile(**{'goal': 'Learn AI', **fields})

    def test_open_weekly_time_ranges_remain_open(self):
        low = LearnerProfile('Learn AI', weekly_time='less_than_1').preferences()['weekly_hours']
        high = LearnerProfile('Learn AI', weekly_time='more_than_5').preferences()['weekly_hours']
        self.assertEqual(low['maximum'], 1)
        self.assertFalse(low['maximum_inclusive'])
        self.assertIsNone(high['maximum'])
        self.assertFalse(high['minimum_inclusive'])

    def test_terminal_run_saves_json_without_site_packages_or_api_keys(self):
        script = Path(__file__).resolve().parents[1] / 'main.py'
        environment = {key: value for key, value in os.environ.items() if not key.startswith('GEMINI_')}
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'profile.json'
            arguments = [sys.executable, '-S', str(script), '--save-profile', str(destination)]
            answers = 'Learn Python\n1\n\n1\n2\n\n3\n'
            result = subprocess.run(arguments, input=answers, text=True, capture_output=True, env=environment)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Your learner profile', result.stdout)
            self.assertIn('Package size: 3 courses', result.stdout)
            saved = json.loads(destination.read_text(encoding='utf-8'))
            self.assertEqual(saved['course_count'], 3)
            self.assertEqual(saved['preferences']['difficulty_target'], {'beginner': 2, 'intermediate': 1})
            retry = subprocess.run(arguments, input=answers, text=True, capture_output=True, env=environment)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual(json.loads(destination.read_text(encoding='utf-8')), saved)

    def test_cancelled_questionnaire_does_not_save_partial_profile(self):
        script = Path(__file__).resolve().parents[1] / 'main.py'
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'profile.json'
            result = subprocess.run(
                [sys.executable, '-S', str(script), '--save-profile', str(destination)],
                input='Learn AI\n', text=True, capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(destination.exists())
            self.assertIn('cancelled', result.stderr)


if __name__ == '__main__':
    unittest.main()
