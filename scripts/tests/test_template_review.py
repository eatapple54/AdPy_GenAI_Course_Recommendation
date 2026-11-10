import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from scripts.adpy_genai_course_recommendation.profiles import LearnerProfile
from scripts.adpy_genai_course_recommendation.template_planner import TemplatePlan
from scripts.adpy_genai_course_recommendation.templates import ADDITIONAL_TEMPLATES
from scripts.adpy_genai_course_recommendation.template_review import (
    AcceptedPlan, available_plan_path, review_template, save_accepted_plan,
)
from scripts.adpy_genai_course_recommendation import questionnaire


def outline_for(profile):
    template = ADDITIONAL_TEMPLATES[0]
    sections = template.sections
    if profile.course_count == 5:
        sections += (replace(sections[0], section_id='review', title='Review the Results'),)
    template = replace(template, sections=sections[:profile.course_count])
    return TemplatePlan(template, 'adapted', 'The outline fits the stated learning goal.')


class TemplateReviewTests(unittest.TestCase):
    def setUp(self):
        self.profile = LearnerProfile('Use AI at work')
        self.planner = Mock(side_effect=outline_for)
        self.messages = []

    def review(self, answers, **kwargs):
        return review_template(
            self.profile, planner=self.planner,
            read=Mock(side_effect=answers), write=self.messages.append, **kwargs,
        )

    def test_acceptance_displays_sections_and_keeps_profile_and_outline_together(self):
        accepted = self.review(['1'])
        self.assertEqual(accepted.profile, self.profile)
        self.assertEqual(accepted.plan.template, outline_for(self.profile).template)
        output = '\n'.join(self.messages)
        self.assertIn('Why this outline:', output)
        self.assertIn('Objective:', output)
        self.assertIn('Preferred difficulty:', output)
        self.assertIn('not been checked', output)

    def test_goal_revision_clears_old_direction_and_preserves_other_answers(self):
        self.profile = replace(self.profile, template_direction='Marketing')
        accepted = self.review(['2', 'Analyze financial data', '1'])
        self.assertEqual(accepted.profile.goal, 'Analyze financial data')
        self.assertEqual(accepted.profile.template_direction, '')
        self.assertEqual(accepted.profile.weekly_time, self.profile.weekly_time)
        self.assertEqual(self.planner.call_count, 2)
        self.assertEqual(self.profile.goal, 'Use AI at work')

    def test_count_revision_validates_before_regenerating(self):
        accepted = self.review(['3', '6', '3', '5', '1'])
        self.assertEqual(accepted.profile.course_count, 5)
        self.assertEqual(len(accepted.plan.template.sections), 5)
        self.assertEqual(self.planner.call_count, 2)

    def test_direction_is_passed_to_the_next_planning_request(self):
        accepted = self.review(['4', 'AI for finance', '1'])
        self.assertEqual(accepted.profile.template_direction, 'AI for finance')
        self.assertEqual(self.planner.call_args.args[0].template_direction, 'AI for finance')

    def test_all_answers_can_be_replaced(self):
        revised = LearnerProfile('Learn AI concepts', course_count=3, learning_style='conceptual')
        collect = Mock(return_value=revised)
        accepted = self.review(['5', '1'], collect_again=collect)
        self.assertEqual(accepted.profile, revised)
        self.assertEqual(len(accepted.plan.template.sections), 3)
        collect.assert_called_once()

    def test_invalid_and_unchanged_answers_do_not_trigger_new_api_calls(self):
        accepted = self.review(['invalid', '2', '', '3', '4', '1'])
        self.assertIsNotNone(accepted)
        self.assertEqual(self.planner.call_count, 1)

    def test_cancel_and_end_of_input_never_accept_a_draft(self):
        self.assertIsNone(self.review(['6']))
        with self.assertRaises(EOFError):
            review_template(self.profile, planner=self.planner, read=Mock(side_effect=EOFError), write=lambda _: None)

    def test_mismatched_outline_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'section count'):
            AcceptedPlan(replace(self.profile, course_count=3), outline_for(self.profile))

    def test_saved_bundle_is_versioned_and_existing_files_are_preserved(self):
        accepted = self.review(['1'])
        with tempfile.TemporaryDirectory() as directory:
            destination = available_plan_path(Path(directory))
            save_accepted_plan(accepted, destination)
            saved = json.loads(destination.read_text(encoding='utf-8'))
            self.assertEqual(saved['schema_version'], 1)
            self.assertEqual(saved['course_source'], 'local_catalog_only')
            self.assertEqual(saved['profile']['course_count'], len(saved['plan']['template']['sections']))
            self.assertIn('accepted_at', saved)
            self.assertEqual(available_plan_path(Path(directory)).name, 'accepted_plan_1.json')
            with self.assertRaises(FileExistsError):
                save_accepted_plan(accepted, destination)
            self.assertEqual(json.loads(destination.read_text(encoding='utf-8')), saved)

    def test_cli_saves_final_revised_profile_with_accepted_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'accepted.json'
            profile_path = Path(directory) / 'profile.json'
            real_review = review_template
            def scripted_review(profile, **kwargs):
                return real_review(profile, **kwargs, read=Mock(side_effect=['3', '3', '1']), write=lambda _: None)

            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(questionnaire, 'collect_profile', return_value=self.profile))
                stack.enter_context(patch('dotenv.load_dotenv', return_value=False))
                stack.enter_context(patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key', 'GEMINI_TEMPLATE_MODEL': 'test-model'}))
                stack.enter_context(patch('google.genai.Client'))
                stack.enter_context(patch('scripts.adpy_genai_course_recommendation.template_planner.plan_template', side_effect=lambda profile, **_: outline_for(profile)))
                stack.enter_context(patch('scripts.adpy_genai_course_recommendation.template_review.review_template', side_effect=scripted_review))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                questionnaire.main(['--plan-template', '--save-plan', str(destination), '--save-profile', str(profile_path)])
            saved = json.loads(destination.read_text(encoding='utf-8'))
            saved_profile = json.loads(profile_path.read_text(encoding='utf-8'))
            self.assertEqual(saved['profile']['course_count'], 3)
            self.assertEqual(saved['profile'], saved_profile)
            self.assertEqual(len(saved['plan']['template']['sections']), 3)

    def test_cli_cancellation_saves_neither_profile_nor_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'accepted.json'
            profile_path = Path(directory) / 'profile.json'
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(questionnaire, 'collect_profile', return_value=self.profile))
                stack.enter_context(patch('dotenv.load_dotenv', return_value=False))
                stack.enter_context(patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key', 'GEMINI_TEMPLATE_MODEL': 'test-model'}))
                stack.enter_context(patch('google.genai.Client'))
                stack.enter_context(patch('scripts.adpy_genai_course_recommendation.template_review.review_template', return_value=None))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                questionnaire.main(['--plan-template', '--save-plan', str(destination), '--save-profile', str(profile_path)])
            self.assertFalse(destination.exists())
            self.assertFalse(profile_path.exists())


if __name__ == '__main__':
    unittest.main()
