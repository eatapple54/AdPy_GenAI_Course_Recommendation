"""Verify final recommendations against a current source catalog, without APIs."""

import contextlib
from dataclasses import replace
import hashlib
import io
import math
from pathlib import Path

import pandas as pd


def verify_package_catalog(selection, *, catalog_file: Path | None = None):
    """Fail closed if any chosen ID or course metadata is absent/stale.

    The default source is data/<catalog recorded by retrieval>. An explicit source
    path supports relocated catalogs. No Parquet snapshot, AI answer, or report
    source flag is accepted as proof that a course belongs to the current catalog.
    """
    if not selection.selected:
        return selection
    if catalog_file is None:
        name = selection.report.catalog
        if Path(name).name != name:
            raise ValueError('The recorded catalog must be a filename inside data/. Use --catalog-file for an explicit source.')
        catalog_file = Path(__file__).resolve().parents[2] / 'data' / name
    catalog_file = Path(catalog_file).resolve()
    extension = catalog_file.suffix.lower()
    if extension not in ('.csv', '.xlsx', '.xls'):
        raise ValueError('Catalog verification requires a source CSV or Excel file.')
    if not catalog_file.is_file():
        raise FileNotFoundError(f'Source catalog not found: {catalog_file}. Supply --catalog-file PATH.')
    try:
        from scripts.preprocessing import preprocess_data
    except ModuleNotFoundError as error:
        if error.name != 'scripts':
            raise
        from preprocessing import preprocess_data

    raw = pd.read_csv(catalog_file) if extension == '.csv' else pd.read_excel(catalog_file)
    # Preprocessing assigns the same stable IDs and normalizes the same metadata
    # as index creation. Suppress progress messages in JSON-mode callers.
    with contextlib.redirect_stdout(io.StringIO()):
        cleaned = preprocess_data({catalog_file.name: raw})[catalog_file.name]
    catalog = cleaned.set_index('course_id')
    for assessment in selection.selected:
        course = assessment.course
        if course.course_id not in catalog.index:
            raise ValueError(f'Course {course.course_id!r} is not in the source catalog. No final package will be displayed. Regenerate candidates from this catalog.')
        row = catalog.loc[course.course_id]
        for field, column in (
            ('course_name', 'course_name'), ('evidence_text', 'embedding_text'),
            ('difficulty', 'difficulty_level'), ('course_url', 'course_url'),
            ('provider', 'university_industry_partner_name'),
        ):
            value = row[column]
            expected = None if pd.isna(value) else str(value)
            if getattr(course, field) != expected:
                raise ValueError(f'Catalog metadata changed for course {course.course_id!r} ({field}). Rebuild embeddings and regenerate candidates before selecting a package.')
        hours = row['avg_total_learning_hours']
        expected_hours = None if pd.isna(hours) else float(hours)
        if ((course.hours is None) != (expected_hours is None) or
                (course.hours is not None and not math.isclose(course.hours, expected_hours, rel_tol=1e-9, abs_tol=1e-9))):
            raise ValueError(f'Catalog duration changed for course {course.course_id!r}. Regenerate candidates before selecting a package.')
    return replace(selection, catalog_verification={
        'source_file': str(catalog_file),
        'source_sha256': hashlib.sha256(catalog_file.read_bytes()).hexdigest(),
        'verified_course_ids': [a.course.course_id for a in selection.selected],
    })
