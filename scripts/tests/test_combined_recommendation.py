import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.adpy_genai_course_recommendation import questionnaire, retrieval_cli
from scripts.adpy_genai_course_recommendation.template_review import save_accepted_plan
from scripts.tests.test_catalog_validation import write_catalog
from scripts.tests.test_package_selection import assessment, report_for


class CombinedRecommendationTests(unittest.TestCase):
    def fixture(self, directory):
        report = report_for([
            [assessment('one'), assessment('one_alternative', .7)],
            [assessment('two'), assessment('two_alternative', .7)],
            [assessment('three'), assessment('three_alternative', .7)],
        ])
        return write_catalog(report, Path(directory) / 'local.csv')

    def test_default_shows_only_the_verified_final_package_without_intermediate_files(self):
        with tempfile.TemporaryDirectory() as directory:
            report, catalog = self.fixture(directory)
            messages = []
            result = retrieval_cli.finish_recommendation(report, catalog_file=catalog, write=messages.append)
            output = '\n'.join(messages)
            self.assertIn('Recommended package:', output)
            self.assertNotIn('Local-catalog candidates:', output)
            self.assertNotIn('Course one_alternative', output)
            self.assertEqual(len(result.selected), 3)
            self.assertIsNotNone(result.catalog_verification)
            self.assertEqual([p.name for p in Path(directory).iterdir()], ['local.csv'])

    def test_show_candidates_opt_in_includes_candidates_and_the_final_package(self):
        with tempfile.TemporaryDirectory() as directory:
            report, catalog = self.fixture(directory)
            messages = []
            retrieval_cli.finish_recommendation(report, catalog_file=catalog, show_candidates=True, write=messages.append)
            output = '\n'.join(messages)
            self.assertIn('Local-catalog candidates:', output)
            self.assertIn('Course one_alternative', output)
            self.assertIn('Recommended package:', output)

    def test_intermediate_and_package_exports_are_independent_and_preserve_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            report, catalog = self.fixture(directory)
            candidates = Path(directory) / 'candidates.json'
            package = Path(directory) / 'package.json'
            retrieval_cli.finish_recommendation(report, catalog_file=catalog, save_candidates=candidates,
                                                 save_package_to=package, write=lambda _: None)
            saved_candidates = json.loads(candidates.read_text(encoding='utf-8'))
            saved_package = json.loads(package.read_text(encoding='utf-8'))
            self.assertFalse(saved_candidates['final_package_selected'])
            self.assertTrue(saved_package['final_package_selected'])
            self.assertEqual(len(saved_package['catalog_verification']['verified_course_ids']), 3)

    def test_saved_plan_command_returns_final_json_without_replanning(self):
        with tempfile.TemporaryDirectory() as directory:
            report, catalog = self.fixture(directory)
            source, destination = Path(directory) / 'plan.json', Path(directory) / 'package.json'
            save_accepted_plan(report.accepted, source)
            output = io.StringIO()
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch('dotenv.load_dotenv', return_value=False))
                stack.enter_context(patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key', 'GEMINI_TEMPLATE_MODEL': 'test-model'}))
                def retrieve(*args, **kwargs):
                    print('Backend loading output')
                    return report
                mocked = stack.enter_context(patch.object(retrieval_cli, 'retrieve_from_catalog', side_effect=retrieve))
                stack.enter_context(contextlib.redirect_stdout(output))
                stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
                retrieval_cli.main([str(source), '--catalog-file', str(catalog), '--json', '--save-package', str(destination)])
            saved = json.loads(output.getvalue())
            self.assertEqual(saved['status'], 'package_selected')
            self.assertEqual(saved, json.loads(destination.read_text(encoding='utf-8')))
            self.assertEqual(mocked.call_count, 1)

    def test_questionnaire_retrieves_selects_and_saves_package_in_one_run(self):
        with tempfile.TemporaryDirectory() as directory:
            report, catalog = self.fixture(directory)
            plan, package = Path(directory) / 'plan.json', Path(directory) / 'package.json'
            output = io.StringIO()
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(questionnaire, 'collect_profile', return_value=report.accepted.profile))
                stack.enter_context(patch('dotenv.load_dotenv', return_value=False))
                stack.enter_context(patch.dict('os.environ', {'GEMINI_API_KEY': 'test-key', 'GEMINI_TEMPLATE_MODEL': 'test-model'}))
                stack.enter_context(patch('google.genai.Client'))
                stack.enter_context(patch('scripts.adpy_genai_course_recommendation.template_review.review_template', return_value=report.accepted))
                stack.enter_context(patch.object(retrieval_cli, 'retrieve_from_catalog', return_value=report))
                stack.enter_context(contextlib.redirect_stdout(output))
                questionnaire.main(['--plan-template', '--retrieve-courses', '--save-plan', str(plan),
                                    '--save-package', str(package), '--catalog-file', str(catalog)])
            self.assertIn('Recommended package:', output.getvalue())
            self.assertNotIn('Local-catalog candidates:', output.getvalue())
            self.assertTrue(plan.is_file())
            self.assertTrue(json.loads(package.read_text(encoding='utf-8'))['final_package_selected'])

    def test_verification_cannot_be_bypassed_by_combined_output(self):
        with tempfile.TemporaryDirectory() as directory:
            report, catalog = self.fixture(directory)
            # The original row is no longer a member of the current source catalog.
            import pandas as pd
            raw = pd.read_csv(catalog)
            raw.iloc[1:].to_csv(catalog, index=False)
            output = []
            destination = Path(directory) / 'package.json'
            with self.assertRaisesRegex(ValueError, 'not in the source catalog'):
                retrieval_cli.finish_recommendation(report, catalog_file=catalog, save_package_to=destination, write=output.append)
            self.assertFalse(destination.exists())
            self.assertFalse(output)

    def test_candidate_flags_are_rejected_without_retrieval_or_with_json(self):
        for arguments in (['--show-candidates'], ['--save-package', 'output.json'],
                          ['--plan-template', '--retrieve-courses', '--json', '--show-candidates']):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exited:
                    questionnaire.main(arguments)
                self.assertEqual(exited.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
