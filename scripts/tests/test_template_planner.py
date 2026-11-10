import json
import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.adpy_genai_course_recommendation.template_planner import LearnerProfile, plan_template
from scripts.adpy_genai_course_recommendation.templates import ADDITIONAL_TEMPLATES


def json_response(payload):
    return SimpleNamespace(text=json.dumps(payload))


def template_payload(count, template_id='custom_learning'):
    payload = asdict(ADDITIONAL_TEMPLATES[0])
    payload.pop('source_urls')
    payload['template_id'] = template_id
    sections = list(payload['sections'])
    if count == 5:
        sections.append({**sections[0], 'section_id': 'review', 'title': 'Review and Evaluation'})
    payload['sections'] = sections[:count]
    return json.loads(json.dumps(payload))


class TemplatePlannerTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.profile = LearnerProfile('Improve my office productivity')
        self.existing = ADDITIONAL_TEMPLATES[0]
        self.selection = {'template_id': self.existing.template_id, 'reason': 'Matches office tasks.'}

    def test_existing_match_does_not_search_web(self):
        self.client.models.generate_content.return_value = json_response(self.selection)
        plan = plan_template(self.profile, client=self.client, model='test-model')
        self.assertEqual(plan.origin, 'existing')
        self.assertEqual(plan.template, self.existing)
        self.assertEqual(self.client.models.generate_content.call_count, 1)
        self.assertFalse(self.client.models.generate_content.call_args.kwargs['config'].tools)

    def test_existing_outline_adapts_to_three_or_five_courses(self):
        for count in (3, 5):
            with self.subTest(count=count):
                self.client.reset_mock()
                self.client.models.generate_content.side_effect = [
                    json_response(self.selection), json_response(template_payload(count)),
                ]
                plan = plan_template(self.profile, client=self.client, model='test-model', course_count=count)
                self.assertEqual(len(plan.template.sections), count)
                self.assertEqual(plan.origin, 'adapted')
                self.assertEqual(plan.template.source_urls, self.existing.source_urls)
                for call in self.client.models.generate_content.call_args_list:
                    self.assertFalse(call.kwargs['config'].tools)

    def test_custom_outline_uses_web_evidence_and_preserves_metadata(self):
        metadata = {
            'web_search_queries': ['learning paths for a new subject'],
            'grounding_chunks': [{'web': {'uri': 'https://provider.example/path', 'title': 'Learning path'}}],
            'search_entry_point': {'rendered_content': '<div>Search suggestions</div>'},
        }
        grounding = SimpleNamespace(
            grounding_chunks=[SimpleNamespace(web=SimpleNamespace(uri='https://provider.example/path'))],
            web_search_queries=metadata['web_search_queries'],
            model_dump=Mock(return_value=metadata),
        )
        research = SimpleNamespace(
            text='A source-backed learning sequence.',
            candidates=[SimpleNamespace(grounding_metadata=grounding)],
        )
        self.client.models.generate_content.side_effect = [
            json_response({'template_id': None, 'reason': 'Existing subjects do not fit.'}),
            research, json_response(template_payload(3)),
        ]
        plan = plan_template(self.profile, client=self.client, model='test-model', course_count=3)
        self.assertEqual(plan.origin, 'web_generated')
        self.assertEqual(plan.template.source_urls, ('https://provider.example/path',))
        self.assertEqual(plan.to_dict()['grounding_metadata'], metadata)
        calls = self.client.models.generate_content.call_args_list
        self.assertIsNotNone(calls[1].kwargs['config'].tools[0].google_search)
        self.assertFalse(calls[2].kwargs['config'].tools)

    def test_missing_web_evidence_is_not_accepted(self):
        self.client.models.generate_content.side_effect = [
            json_response({'template_id': None, 'reason': 'Different subject.'}),
            SimpleNamespace(text='An unsupported outline.', candidates=[]),
        ]
        with self.assertRaisesRegex(ValueError, 'search-backed sources'):
            plan_template(self.profile, client=self.client, model='test-model')
        self.assertEqual(self.client.models.generate_content.call_count, 2)

    def test_invalid_requested_count_fails_before_api_call(self):
        for count in (2, 6, 3.0, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'course_count'):
                plan_template(self.profile, client=self.client, model='test-model', course_count=count)
        self.client.models.generate_content.assert_not_called()

    def test_wrong_generated_count_is_rejected(self):
        self.client.models.generate_content.side_effect = [
            json_response(self.selection), json_response(template_payload(3)),
        ]
        with self.assertRaisesRegex(ValueError, 'exactly 5'):
            plan_template(self.profile, client=self.client, model='test-model', course_count=5)

    def test_unknown_template_or_malformed_selection_is_rejected(self):
        for selection in (
            {'template_id': 'invented', 'reason': 'Unknown ID.'},
            {'reason': 'Missing ID.'}, {'template_id': None, 'reason': ''},
        ):
            with self.subTest(selection=selection):
                self.client.models.generate_content.return_value = json_response(selection)
                with self.assertRaises(ValueError):
                    plan_template(self.profile, client=self.client, model='test-model')

    def test_duplicate_sections_and_out_of_range_templates_are_rejected(self):
        for sections in (
            self.existing.sections[:2],
            self.existing.sections + self.existing.sections[:2],
            (self.existing.sections[0],) * 3,
        ):
            with self.subTest(count=len(sections)), self.assertRaises(ValueError):
                replace(self.existing, sections=sections)

    def test_invalid_model_json_is_rejected(self):
        self.client.models.generate_content.return_value = SimpleNamespace(text='not JSON')
        with self.assertRaisesRegex(ValueError, 'valid JSON'):
            plan_template(self.profile, client=self.client, model='test-model')


if __name__ == '__main__':
    unittest.main()
