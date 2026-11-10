import contextlib
import io
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.preprocessing import preprocess_data
from scripts.adpy_genai_course_recommendation.catalog_validation import verify_package_catalog
from scripts.adpy_genai_course_recommendation.package_selection import select_package


def write_catalog(report, destination):
    courses = {a.course.course_id: a.course for section in report.sections for a in section.assessments}
    raw = pd.DataFrame([{
        'Course ID': c.course_id, 'Course Name': c.course_name,
        'Course Description': c.evidence_text, 'Difficulty Level': c.difficulty,
        'Avg Total Learning Hours': c.hours, 'Course URL': c.course_url,
        'University / Industry Partner Name': c.provider,
    } for c in courses.values()])
    raw.to_csv(destination, index=False)
    # Read using the same reader as production to preserve CSV missing-value rules.
    with contextlib.redirect_stdout(io.StringIO()):
        cleaned = preprocess_data({destination.name: pd.read_csv(destination)})[destination.name].set_index('course_id')
    sections = tuple(replace(section, assessments=tuple(
        replace(a, course=replace(a.course, evidence_text=cleaned.loc[a.course.course_id, 'embedding_text']))
        for a in section.assessments
    )) for section in report.sections)
    return replace(report, sections=sections), destination


class CatalogValidationTests(unittest.TestCase):
    def setUp(self):
        from scripts.tests.test_package_selection import assessment, report_for
        self.report = report_for([[assessment('one')], [assessment('two')], [assessment('three')]])

    def test_every_recommended_course_is_verified_against_the_source_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            report, source = write_catalog(self.report, Path(directory) / 'local.csv')
            verified = verify_package_catalog(select_package(report), catalog_file=source)
            self.assertEqual(verified.catalog_verification['verified_course_ids'], ['one', 'two', 'three'])
            self.assertEqual(len(verified.catalog_verification['source_sha256']), 64)
            self.assertEqual(verified.to_dict()['catalog_verification']['source_file'], str(source.resolve()))

    def test_course_missing_from_catalog_is_rejected_even_when_report_claims_local_source(self):
        with tempfile.TemporaryDirectory() as directory:
            report, source = write_catalog(self.report, Path(directory) / 'local.csv')
            raw = pd.read_csv(source)
            raw.iloc[1:].to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, 'not in the source catalog'):
                verify_package_catalog(select_package(report), catalog_file=source)

    def test_changed_course_name_url_evidence_or_hours_cannot_be_recommended(self):
        changes = {'Course Name': 'Invented external course', 'Course URL': 'https://external.example/course',
                   'Course Description': 'New material', 'Avg Total Learning Hours': 999}
        for column, value in changes.items():
            with self.subTest(column=column), tempfile.TemporaryDirectory() as directory:
                report, source = write_catalog(self.report, Path(directory) / 'local.csv')
                raw = pd.read_csv(source)
                raw.loc[0, column] = value
                raw.to_csv(source, index=False)
                with self.assertRaisesRegex(ValueError, 'changed'):
                    verify_package_catalog(select_package(report), catalog_file=source)

    def test_missing_catalog_has_no_silent_bypass(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                verify_package_catalog(select_package(self.report), catalog_file=Path(directory) / 'missing.xlsx')

    def test_template_topics_are_not_displayed_as_catalog_course_names(self):
        from scripts.adpy_genai_course_recommendation.template_review import display_template
        messages = []
        display_template(self.report.accepted.profile, self.report.accepted.plan, write=messages.append)
        output = '\n'.join(messages)
        self.assertIn('not course names', output)
        self.assertIn('No courses have been selected', output)
        self.assertNotIn('https://', output)


if __name__ == '__main__':
    unittest.main()
