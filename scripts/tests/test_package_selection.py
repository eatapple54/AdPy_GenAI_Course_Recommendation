import contextlib
import io
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import select_package as cli
from scripts.adpy_genai_course_recommendation.package_selection import (
    display_package, load_candidate_report, pacing_for, save_package, select_package,
)
from scripts.adpy_genai_course_recommendation.profiles import LearnerProfile
from scripts.adpy_genai_course_recommendation.section_retrieval import (
    CatalogCandidate, CandidateAssessment, RetrievalReport, SectionCandidates, save_report,
)
from scripts.adpy_genai_course_recommendation.template_planner import TemplatePlan
from scripts.adpy_genai_course_recommendation.template_review import AcceptedPlan
from scripts.adpy_genai_course_recommendation.templates import ADDITIONAL_TEMPLATES


def assessment(course_id, relevance=0.9, **kwargs):
    course = CatalogCandidate(
        course_id, 'Course ' + course_id, 'Hands-on tutorial in a distinct applied subject: ' + course_id,
        0.8, 'BEGINNER', 3., 'https://catalog.example/courses/' + course_id,
    )
    return CandidateAssessment(replace(course, **kwargs), True, relevance, 'good', 'Directly supports the section.')


def report_for(pools, **profile_args):
    count = len(pools)
    sections = ADDITIONAL_TEMPLATES[0].sections
    if count == 5:
        sections += (replace(sections[0], section_id='review', title='Review and Evaluate'),)
    template = replace(ADDITIONAL_TEMPLATES[0], sections=sections[:count])
    accepted = AcceptedPlan(LearnerProfile('Apply AI at work', course_count=count, **profile_args),
                            TemplatePlan(template, 'adapted', 'Fits the learner goal.'))
    results = tuple(SectionCandidates(section, section.retrieval_query, tuple(pool),
                                     None if any(a.eligible for a in pool) else 'No suitable retrieved candidates.')
                    for section, pool in zip(template.sections, pools))
    return RetrievalReport(accepted, 'local.xlsx', 'minilm', 'test-model', 10, results)


class PackageSelectionTests(unittest.TestCase):
    def test_global_comparison_finds_a_better_assignment_than_greedy_choices(self):
        shared = assessment('shared', .99)
        report = report_for([
            [shared, assessment('alternative', .8)],
            [shared, assessment('poor', .1)], [assessment('third')],
        ])
        result = select_package(report)
        self.assertEqual([a.course.course_id for a in result.selected], ['alternative', 'shared', 'third'])
        self.assertEqual(result.combinations_examined, 4)
        self.assertEqual(result.valid_combinations, 3)

    def test_packages_have_exactly_three_to_five_courses_in_template_order(self):
        for count in (3, 4, 5):
            with self.subTest(count=count):
                report = report_for([[assessment(str(i))] for i in range(count)])
                result = select_package(report)
                self.assertEqual(len(result.selected), count)
                self.assertEqual([a.course.course_id for a in result.selected], [str(i) for i in range(count)])
                self.assertTrue(result.to_dict()['final_package_selected'])

    def test_duplicate_course_ids_cannot_fill_multiple_sections(self):
        shared = assessment('one')
        result = select_package(report_for([[shared], [shared], [assessment('third')]]))
        self.assertFalse(result.selected)
        self.assertEqual(result.valid_combinations, 0)
        self.assertEqual(result.to_dict()['status'], 'no_feasible_package')
        self.assertIn('distinct', result.warnings[0])

    def test_tracking_url_aliases_are_the_same_course_for_selection(self):
        first = assessment('one', course_url='https://catalog.example/course?utm_source=test#lesson')
        alias = assessment('two', course_url='http://CATALOG.example/course/')
        alternate = assessment('other', .8)
        result = select_package(report_for([[first], [alias, alternate], [assessment('third')]]))
        self.assertEqual(result.selected[1].course.course_id, 'other')

    def test_a_coverage_gap_never_produces_a_partial_package(self):
        result = select_package(report_for([[assessment('one')], [], [assessment('three')]]))
        self.assertEqual(result.selected, ())
        self.assertIsNone(result.pacing)
        self.assertEqual(result.combinations_examined, 0)
        self.assertIn('No suitable', result.warnings[0])

    def test_rejected_and_too_advanced_courses_are_not_selected(self):
        unrelated = replace(assessment('unrelated', 1.), suitable=False)
        advanced = replace(assessment('advanced', 1.), skill_fit='too_advanced')
        result = select_package(report_for([[unrelated, advanced, assessment('good', .8)],
                                           [assessment('two')], [assessment('three')]]))
        self.assertEqual(result.selected[0].course.course_id, 'good')

    def test_substantial_content_overlap_can_outweigh_a_small_relevance_gain(self):
        repeated = 'Description: Hands-on tutorial teaches deployment monitoring debugging testing evaluation retrieval indexing orchestration automation tracing reporting storage networking packaging.'
        one = assessment('one', evidence_text=repeated)
        two = assessment('two', evidence_text=repeated)
        duplicate = assessment('duplicate', 1., evidence_text=repeated)
        distinct = assessment('distinct', .95, evidence_text='Hands-on tutorial in financial spreadsheet modeling and valuation.')
        result = select_package(report_for([[one], [two], [duplicate, distinct]]))
        self.assertEqual(result.selected[2].course.course_id, 'distinct')
        self.assertGreater(result.components['overlap_penalty'], 0)

    def test_learning_style_preference_breaks_an_otherwise_equal_choice(self):
        practical = assessment('practical', evidence_text='Hands-on guided project with coding exercises.')
        conceptual = assessment('conceptual', evidence_text='Theoretical principles and conceptual foundations.')
        result = select_package(report_for([[assessment('one')], [conceptual],
                                           [replace(conceptual, course=replace(conceptual.course, course_id='other', course_url=None)), practical]],
                                          learning_style='hands_on'))
        self.assertEqual(result.selected[2].course.course_id, 'practical')

    def test_progression_warning_preserves_required_section_order(self):
        result = select_package(report_for([[assessment('advanced_first', difficulty='INTERMEDIATE')],
                                           [assessment('basic_later')], [assessment('last')]]))
        self.assertEqual(result.selected[0].course.course_id, 'advanced_first')
        self.assertLess(result.components['progression'], 1.)
        self.assertTrue(any('progression' in warning for warning in result.warnings))

    def test_missing_hours_do_not_become_zero_or_a_complete_schedule(self):
        result = select_package(report_for([[assessment('one', hours=None)], [assessment('two')], [assessment('three')]]))
        self.assertEqual(result.pacing.known_hours, 6.)
        self.assertIsNone(result.pacing.total_hours)
        self.assertIsNone(result.pacing.maximum_weeks)
        self.assertEqual(result.pacing.missing_duration_count, 1)
        output = []
        display_package(result, write=output.append)
        self.assertIn('Duration unknown', '\n'.join(output))
        self.assertIn('cannot be estimated', result.pacing.summary)

    def test_pacing_uses_finite_and_open_ended_weekly_ranges_honestly(self):
        courses = tuple(assessment(str(i)).course for i in range(3))
        expected = {'1_to_2': (5, 9), '3_to_5': (2, 3), 'less_than_1': (10, None), 'more_than_5': (1, 2)}
        for weekly, weeks in expected.items():
            with self.subTest(weekly=weekly):
                pacing = pacing_for(courses, LearnerProfile('Learn AI', weekly_time=weekly))
                self.assertEqual((pacing.minimum_weeks, pacing.maximum_weeks), weeks)

    def test_unknown_difficulty_and_style_remain_explicit_uncertainties(self):
        unknown = assessment('unknown', difficulty=None, evidence_text='An overview of available AI tools.')
        result = select_package(report_for([[unknown], [assessment('two')], [assessment('three')]]))
        self.assertTrue(result.selected)
        self.assertLess(result.components['difficulty_mix'], 1.)
        self.assertTrue(any('difficulty is unknown' in warning for warning in result.warnings))
        self.assertTrue(any('learning style is unknown' in warning for warning in result.warnings))

    def test_ties_are_deterministic_regardless_of_candidate_order(self):
        left, right = assessment('a'), assessment('b')
        pools = [[left, right], [assessment('two')], [assessment('three')]]
        first = select_package(report_for(pools))
        second = select_package(report_for([list(reversed(pools[0])), *pools[1:]]))
        self.assertEqual([a.course.course_id for a in first.selected], [a.course.course_id for a in second.selected])

    def test_saved_report_validation_rejects_forged_categories_and_conflicting_metadata(self):
        report = report_for([[assessment('one')], [assessment('two')], [assessment('three')]])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'candidates.json'
            save_report(report, source)
            self.assertEqual(load_candidate_report(source).accepted.profile, report.accepted.profile)
            base = json.loads(source.read_text(encoding='utf-8'))
            for case in ('missing_section', 'reordered_sections', 'false_eligibility', 'nan_hours', 'boolean_hours'):
                payload = json.loads(json.dumps(base))
                if case == 'missing_section':
                    payload['sections'].pop()
                elif case == 'reordered_sections':
                    payload['sections'].reverse()
                elif case == 'false_eligibility':
                    payload['sections'][0]['matches'][0]['suitable'] = False
                else:
                    payload['sections'][0]['matches'][0]['course']['hours'] = float('nan') if case == 'nan_hours' else True
                source.write_text(json.dumps(payload), encoding='utf-8')
                with self.subTest(case=case), self.assertRaises(ValueError):
                    load_candidate_report(source)
        shared = assessment('shared')
        altered = replace(shared, course=replace(shared.course, hours=10.))
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            select_package(report_for([[shared], [altered], [assessment('third')]]))

    def test_cli_selects_and_saves_without_reading_env_or_calling_ai(self):
        report = report_for([[assessment('one')], [assessment('two')], [assessment('three')]])
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / 'candidates.json', Path(directory) / 'package.json'
            from scripts.tests.test_catalog_validation import write_catalog
            report, catalog_path = write_catalog(report, Path(directory) / 'local.csv')
            save_report(report, source)
            output = io.StringIO()
            with patch('dotenv.load_dotenv', side_effect=AssertionError('Must not read .env')):
                with patch('google.genai.Client', side_effect=AssertionError('Must not call AI')):
                    with contextlib.redirect_stdout(output):
                        cli.main([str(source), '--json', '--catalog-file', str(catalog_path), '--save-package', str(destination)])
            selected = json.loads(output.getvalue())
            self.assertEqual(selected['status'], 'package_selected')
            self.assertEqual(selected, json.loads(destination.read_text(encoding='utf-8')))
            with self.assertRaises(FileExistsError):
                save_package(select_package(report), destination)

    def test_real_terminal_entry_point_reports_infeasibility_and_saves_the_gap(self):
        report = report_for([[assessment('one')], [], [assessment('three')]])
        script = Path(__file__).resolve().parents[1] / 'select_package.py'
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / 'candidates.json', Path(directory) / 'gap.json'
            save_report(report, source)
            run = subprocess.run([sys.executable, str(script), str(source), '--save-package', str(destination)],
                                 text=True, capture_output=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn('No feasible complete package', run.stdout)
            self.assertFalse(json.loads(destination.read_text(encoding='utf-8'))['final_package_selected'])


if __name__ == '__main__':
    unittest.main()
