import contextlib
import io
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from scripts import emb
from scripts.adpy_genai_course_recommendation.catalog_search import CatalogSearch
from scripts.adpy_genai_course_recommendation.profiles import LearnerProfile, SkillRating
from scripts.adpy_genai_course_recommendation.templates import ADDITIONAL_TEMPLATES
from scripts.adpy_genai_course_recommendation.template_planner import TemplatePlan
from scripts.adpy_genai_course_recommendation.template_review import AcceptedPlan, load_accepted_plan, save_accepted_plan
from scripts.adpy_genai_course_recommendation.section_retrieval import (
    CatalogCandidate, CandidateAssessment, display_candidates, evaluate_with_ai,
    retrieve_sections, save_report, section_query,
)
from scripts.adpy_genai_course_recommendation import questionnaire, retrieval_cli


class SectionRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.profile = LearnerProfile('Use AI at work', major='Finance', skills=(SkillRating('Python', 'beginner'),))
        self.template = ADDITIONAL_TEMPLATES[0]
        self.accepted = AcceptedPlan(self.profile, TemplatePlan(self.template, 'existing', 'Fits office work.'))
        self.course = CatalogCandidate('one', 'AI at Work', 'AI assistants for office work.', 0.8,
                                       'BEGINNER', None, 'https://catalog.example/one')
        self.search = Mock(return_value=(self.course,))
        self.evaluate = Mock(side_effect=lambda profile, section, courses: tuple(
            CandidateAssessment(c, True, 0.9, 'good', 'Supports the section objective.') for c in courses
        ))

    def run_retrieval(self, **kwargs):
        return retrieve_sections(self.accepted, search=kwargs.pop('search', self.search),
                                 evaluate=kwargs.pop('evaluate', self.evaluate),
                                 catalog='local.xlsx', embedding_model='minilm', evaluation_model='test-model', **kwargs)

    def test_queries_keep_section_primary_and_do_not_turn_weekly_time_into_hours_filter(self):
        query = section_query(self.template.sections[0], self.profile)
        self.assertTrue(query.startswith(self.template.sections[0].retrieval_query))
        self.assertIn(self.profile.goal, query)
        self.assertIn('Finance', query)
        self.assertNotIn('Python', query)
        report = self.run_retrieval(top_k=10)
        self.assertEqual(len(report.sections), 4)
        self.assertEqual(self.search.call_count, 4)
        self.assertTrue(all(call.args[1] == 10 for call in self.search.call_args_list))
        self.assertEqual(len({call.args[0] for call in self.search.call_args_list}), 4)

    def test_real_embedding_search_is_reused_and_catalog_metadata_remains_authoritative(self):
        metadata = pd.DataFrame({
            'course_id': ['one', 'two', 'three'], 'course_name': ['First', 'Second', 'Third'],
            'embedding_text': ['Office AI', 'Office prompts', 'Advanced unrelated content'],
            'avg_total_learning_hours': [None, 20., 1.], 'difficulty_level': ['BEGINNER'] * 3,
        })
        vectors = np.array([[1., 0.], [0.6, 0.8], [0., 1.]])
        search = CatalogSearch(vectors, metadata, search_courses=emb.search_courses, model_key='minilm')
        with patch.object(emb, 'embed_texts', return_value=np.array([[1., 0.]])):
            courses = search('office AI', 5)
        self.assertEqual([c.course_id for c in courses], ['one', 'two', 'three'])
        self.assertIsNone(courses[0].hours)
        self.assertEqual(courses[1].hours, 20.)
        altered_rows = metadata.iloc[:1].assign(course_name='Invented title', score=0.7)
        source_search = CatalogSearch(vectors, metadata, search_courses=Mock(return_value=altered_rows), model_key='minilm')
        self.assertEqual(source_search('test', 5)[0].course_name, 'First')

    def test_relevance_ranks_candidates_and_too_advanced_is_excluded(self):
        two = replace(self.course, course_id='two', similarity=0.5)
        three = replace(self.course, course_id='three')
        assessments = (
            CandidateAssessment(self.course, True, 0.5, 'good', 'Partial fit.'),
            CandidateAssessment(two, True, 0.9, 'stretch', 'Better objective coverage.'),
            CandidateAssessment(three, True, 1., 'too_advanced', 'Requires skills the learner lacks.'),
        )
        report = self.run_retrieval(search=Mock(return_value=(self.course, two, three)), evaluate=Mock(return_value=assessments))
        self.assertEqual([a.course.course_id for a in report.sections[0].matches], ['two', 'one'])
        self.assertEqual(len(report.to_dict()['sections'][0]['rejected']), 1)

    def test_gap_is_scoped_to_retrieved_pool_and_other_sections_continue(self):
        self.search.side_effect = [(), (self.course,), (self.course,), (self.course,)]
        report = self.run_retrieval()
        self.assertEqual(report.to_dict()['status'], 'coverage_gaps')
        self.assertIn('does not rule out', report.sections[0].gap_reason)
        self.assertIsNone(report.sections[1].gap_reason)
        self.assertEqual(self.evaluate.call_count, 3)
        messages = []
        display_candidates(report, write=messages.append)
        self.assertIn('Duration unknown', '\n'.join(messages))
        self.assertIn('final package must use distinct courses', '\n'.join(messages))

    def test_all_rejected_candidates_produce_an_explicit_gap(self):
        self.evaluate.return_value = None
        self.evaluate.side_effect = lambda p, s, courses: (
            CandidateAssessment(self.course, False, 0.1, 'unknown', 'Different topic.'),
        )
        report = self.run_retrieval()
        self.assertTrue(all(section.gap_reason for section in report.sections))
        self.assertTrue(all(not section.matches for section in report.sections))

    def test_unknown_duplicate_missing_or_substituted_assessments_fail(self):
        unknown = replace(self.course, course_id='external')
        substituted = replace(self.course, course_name='Changed course')
        for courses in ((), (unknown,), (self.course, self.course), (substituted,)):
            with self.subTest(courses=courses), self.assertRaises(ValueError):
                self.run_retrieval(evaluate=Mock(return_value=tuple(
                    CandidateAssessment(c, True, 0.9, 'good', 'Match.') for c in courses
                )))
        with self.assertRaisesRegex(ValueError, 'unique'):
            self.run_retrieval(search=Mock(return_value=(self.course, self.course)))

    def test_invalid_k_is_rejected_before_search(self):
        for top_k in (4, 11, True, 5.0):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                self.run_retrieval(top_k=top_k)
        self.search.assert_not_called()

    def test_ai_assessment_preserves_catalog_identity_and_marks_unknown_prerequisites(self):
        item = {'course_id': 'one', 'suitable': True, 'relevance': 0.9,
                'skill_fit': 'unknown', 'reason': 'Relevant content, prerequisites unspecified.', 'cautions': []}
        target = 'scripts.adpy_genai_course_recommendation.template_planner._json_response'
        with patch(target, return_value={'assessments': [item]}) as generate:
            assessment = evaluate_with_ai(self.profile, self.template.sections[0], (self.course,), client=Mock(), model='test-model')[0]
        self.assertIs(assessment.course, self.course)
        self.assertTrue(assessment.cautions)
        self.assertEqual(generate.call_args.args[3]['profile']['skills'][0]['level'], 'beginner')
        for items in ([], [dict(item, course_id='external')], [item, item], [dict(item, relevance=float('nan'))],
                      [dict(item, suitable='yes')], [dict(item, cautions='not a list')]):
            with self.subTest(items=items), patch(target, return_value={'assessments': items}), self.assertRaises(ValueError):
                evaluate_with_ai(self.profile, self.template.sections[0], (self.course,), client=Mock(), model='test-model')

    def test_adapter_rejects_invalid_index_and_external_results(self):
        metadata = pd.DataFrame({'course_id': ['one'], 'course_name': ['Course'], 'embedding_text': ['Evidence']})
        for vectors in (np.array([1., 0.]), np.array([[float('nan'), 1.]]), np.array([[0., 0.]])):
            with self.subTest(vectors=vectors), self.assertRaises(ValueError):
                CatalogSearch(vectors, metadata, search_courses=Mock(), model_key='minilm')
        rows = metadata.assign(course_id='external', score=0.9)
        search = CatalogSearch(np.array([[1., 0.]]), metadata, search_courses=Mock(return_value=rows), model_key='minilm')
        with self.assertRaisesRegex(ValueError, 'outside'):
            search('test', 5)

    def test_load_plan_recomputes_preferences_and_rejects_drafts(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'accepted.json'
            save_accepted_plan(self.accepted, source)
            payload = json.loads(source.read_text(encoding='utf-8'))
            payload['profile']['preferences'] = {'tampered': True}
            source.write_text(json.dumps(payload), encoding='utf-8')
            loaded = load_accepted_plan(source)
            self.assertEqual(loaded.profile.preferences(), self.profile.preferences())
            self.assertEqual(loaded.plan.template, self.template)
            payload['status'] = 'draft'
            source.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'accepted outline'):
                load_accepted_plan(source)

    def test_report_saves_matches_rejections_and_does_not_overwrite(self):
        report = self.run_retrieval()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / 'candidates.json'
            save_report(report, destination)
            saved = json.loads(destination.read_text(encoding='utf-8'))
            self.assertFalse(saved['final_package_selected'])
            self.assertEqual(saved['course_source'], 'local_catalog_only')
            self.assertIsNone(saved['sections'][0]['matches'][0]['course']['hours'])
            with self.assertRaises(FileExistsError):
                save_report(report, destination)

    def test_saved_plan_cli_uses_existing_outline_without_replanning(self):
        report = self.run_retrieval()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'accepted.json'
            destination = Path(directory) / 'candidates.json'
            save_accepted_plan(self.accepted, source)
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch('dotenv.load_dotenv', return_value=False))
                stack.enter_context(patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key', 'GEMINI_TEMPLATE_MODEL': 'test-model'}))
                retrieve = stack.enter_context(patch.object(retrieval_cli, 'retrieve_from_catalog', return_value=report))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                # This fixture repeats one course across all sections, so the
                # combined workflow correctly cannot construct a full package.
                with self.assertRaises(SystemExit) as exited:
                    retrieval_cli.main([str(source), '--embedding-model', 'minilm', '--top-k', '7', '--save-results', str(destination)])
                self.assertEqual(exited.exception.code, 2)
            self.assertEqual(retrieve.call_args.kwargs['top_k'], 7)
            self.assertEqual(retrieve.call_args.kwargs['embedding_model'], 'minilm')
            self.assertEqual(retrieve.call_args.args[0].profile, self.profile)
            self.assertTrue(destination.is_file())

    def test_catalog_workflow_loads_the_index_once_and_reuses_it(self):
        metadata = pd.DataFrame({
            'course_id': ['one'], 'course_name': ['AI at Work'],
            'embedding_text': ['AI assistants for office work'],
        })
        with contextlib.ExitStack() as stack:
            load = stack.enter_context(patch.object(emb, 'load_index', return_value=(np.array([[1., 0.]]), metadata)))
            embed = stack.enter_context(patch.object(emb, 'embed_texts', return_value=np.array([[1., 0.]])))
            stack.enter_context(patch('google.genai.Client'))
            stack.enter_context(patch(
                'scripts.adpy_genai_course_recommendation.section_retrieval.evaluate_with_ai',
                side_effect=lambda p, s, courses, **_: self.evaluate(p, s, courses),
            ))
            report = retrieval_cli.retrieve_from_catalog(
                self.accepted, catalog='local.xlsx', embedding_model='minilm',
                model='test-model', api_key='test-key', write=lambda _: None,
            )
        load.assert_called_once_with('local.xlsx', 'minilm')
        self.assertEqual(embed.call_count, 4)
        self.assertEqual(len(report.sections), 4)

    def test_interactive_workflow_retrieves_only_after_acceptance(self):
        report = self.run_retrieval()
        with tempfile.TemporaryDirectory() as directory:
            plan_path = Path(directory) / 'accepted.json'
            report_path = Path(directory) / 'report.json'
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(questionnaire, 'collect_profile', return_value=self.profile))
                stack.enter_context(patch('dotenv.load_dotenv', return_value=False))
                stack.enter_context(patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key', 'GEMINI_TEMPLATE_MODEL': 'test-model'}))
                stack.enter_context(patch('google.genai.Client'))
                stack.enter_context(patch('scripts.adpy_genai_course_recommendation.template_review.review_template', return_value=self.accepted))
                retrieve = stack.enter_context(patch.object(retrieval_cli, 'retrieve_from_catalog', return_value=report))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                arguments = ['--plan-template', '--retrieve-courses', '--save-plan', str(plan_path), '--save-candidates', str(report_path)]
                with self.assertRaises(SystemExit) as exited:
                    questionnaire.main(arguments)
                self.assertEqual(exited.exception.code, 2)
            self.assertEqual(retrieve.call_count, 1)
            self.assertTrue(plan_path.is_file())
            self.assertTrue(report_path.is_file())


if __name__ == '__main__':
    unittest.main()
