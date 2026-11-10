"""Deterministic package comparison using previously assessed catalog evidence.

No API clients, model downloads, or environment files are used here. Scores are
heuristic ranking signals, not probabilities or verified prerequisite graphs.
"""

import itertools
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .section_retrieval import (
    CatalogCandidate, CandidateAssessment, RetrievalReport, SectionCandidates,
)
from .template_review import accepted_plan_from_dict
from .templates import TemplateSection

WEIGHTS = {'relevance': 0.55, 'skill_fit': 0.20, 'learning_style': 0.10,
           'difficulty_mix': 0.10, 'progression': 0.05, 'overlap_penalty': 0.15}


def validate_report(report: RetrievalReport):
    expected = report.accepted.plan.template.sections
    if type(report.top_k) is not int or not 5 <= report.top_k <= 10:
        raise ValueError('Candidate report top_k must be from 5 to 10.')
    if len(report.sections) != len(expected):
        raise ValueError('Candidate report must contain every template section exactly once.')
    known_courses = {}
    for result, section in zip(report.sections, expected):
        if result.section != section:
            raise ValueError('Candidate sections must match the accepted template in learning order.')
        if not isinstance(result.query, str) or not result.query.strip():
            raise ValueError('Each candidate section must retain its search query.')
        if len(result.assessments) > report.top_k:
            raise ValueError('A section contains more candidates than its retrieval limit.')
        ids = [a.course.course_id for a in result.assessments]
        if len(set(ids)) != len(ids):
            raise ValueError('A section contains repeated course IDs.')
        if result.gap_reason is not None and (not isinstance(result.gap_reason, str) or not result.gap_reason.strip()):
            raise ValueError('Coverage-gap explanations must be non-empty strings.')
        if bool(result.matches) == bool(result.gap_reason):
            raise ValueError('Coverage-gap status conflicts with eligible candidates.')
        for assessment in result.assessments:
            course = assessment.course
            # Similarity varies by query, but identity, duration, and evidence must not.
            metadata = {key: value for key, value in asdict(course).items() if key != 'similarity'}
            if course.course_id in known_courses and known_courses[course.course_id] != metadata:
                raise ValueError('The same course ID has conflicting catalog metadata across sections.')
            known_courses[course.course_id] = metadata


def load_candidate_report(source: Path) -> RetrievalReport:
    """Validate saved retrieval output rather than trusting its matches/status flags."""
    try:
        raw = json.loads(Path(source).read_text(encoding='utf-8'))
        if type(raw.get('schema_version')) is not int or raw['schema_version'] != 1:
            raise ValueError('Unsupported candidate-report schema version.')
        if raw.get('course_source') != 'local_catalog_only' or raw.get('final_package_selected') is not False:
            raise ValueError('Input must be a local-catalog candidate report, not a selected package.')
        if raw.get('status') not in ('coverage_gaps', 'section_candidates_ready'):
            raise ValueError('Invalid candidate-report status.')
        accepted = accepted_plan_from_dict(raw['accepted_plan'])
        sections = []
        if not isinstance(raw['sections'], list):
            raise ValueError('Candidate sections must be a list.')
        for item in raw['sections']:
            assessments = []
            for key, eligible in (('matches', True), ('rejected', False)):
                if not isinstance(item[key], list):
                    raise ValueError('Candidate matches and rejections must be lists.')
                for entry in item[key]:
                    if not isinstance(entry['cautions'], list):
                        raise ValueError('Candidate cautions must be a list.')
                    course = CatalogCandidate(**entry['course'])
                    for optional in (course.difficulty, course.course_url, course.provider):
                        if optional is not None and not isinstance(optional, str):
                            raise ValueError('Invalid optional catalog text.')
                    assessment = CandidateAssessment(
                        course, entry['suitable'], entry['relevance'], entry['skill_fit'],
                        entry['reason'], tuple(entry['cautions']),
                    )
                    if assessment.eligible != eligible:
                        raise ValueError('Candidate eligibility conflicts with its saved category.')
                    assessments.append(assessment)
            sections.append(SectionCandidates(
                TemplateSection(**item['section']), item['query'], tuple(assessments), item['gap_reason'],
            ))
        for key in ('catalog', 'embedding_model', 'evaluation_model'):
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise ValueError(f'Candidate report requires {key}.')
        report = RetrievalReport(accepted, raw['catalog'], raw['embedding_model'], raw['evaluation_model'],
                                 raw['top_k'], tuple(sections))
        validate_report(report)
        if report.to_dict()['status'] != raw['status']:
            raise ValueError('Saved report status conflicts with section coverage.')
        return report
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Malformed section candidate report.') from error


def canonical_course_url(url):
    if not url:
        return None
    parts = urlsplit(url)
    if parts.scheme.lower() not in ('http', 'https') or not parts.netloc:
        return None
    query = [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
             if not key.lower().startswith('utm_') and key.lower() not in ('gclid', 'fbclid')]
    return urlunsplit(('https', parts.netloc.lower(), parts.path.rstrip('/'), urlencode(sorted(query)), ''))


def estimated_style(course: CatalogCandidate) -> str:
    text = course.evidence_text.casefold()
    practical = bool(re.search(r'\b(?:hands[- ]on|guided project|practical exercises?|coding|labs?|tutorials?|implement\w*)\b|\bbuild(?:ing)? (?:a|an|your)\b', text))
    conceptual = bool(re.search(r'\b(?:theory|theoretical|history|principles|conceptual|foundations|concepts|ethics)\b', text))
    return 'mixed' if practical and conceptual else 'hands_on' if practical else 'conceptual' if conceptual else 'unknown'


def _content_tokens(course):
    # Prefer descriptions to repeated title/domain/skills labels in embedding text.
    text = course.evidence_text.casefold()
    text = text.split('description:', 1)[-1]
    stop = set('the and for with this that from your will into have course learn learning about using their these which you are can how'.split())
    return {word for word in re.findall(r'[a-z]{3,}', text) if word not in stop}


def _overlap(left, right):
    left, right = _content_tokens(left), _content_tokens(right)
    shared = left & right
    if len(shared) < 12:
        return 0.0
    similarity = len(shared) / len(left | right)
    # Penalize substantial content overlap; shared subject terminology is expected.
    return max(0.0, (similarity - 0.55) / 0.45)


@dataclass(frozen=True)
class Pacing:
    known_hours: float
    missing_duration_count: int
    total_hours: float | None
    minimum_weeks: int | None
    maximum_weeks: int | None
    known_workload_minimum_weeks: int | None
    summary: str


def pacing_for(courses, profile) -> Pacing:
    known = math.fsum(course.hours for course in courses if course.hours is not None)
    missing = sum(course.hours is None for course in courses)
    bounds = profile.preferences()['weekly_hours']
    low, high = bounds['minimum'], bounds['maximum']
    minimum = None
    if known > 0 and high is not None:
        minimum = math.ceil(known / high) if bounds['maximum_inclusive'] else math.floor(known / high) + 1
    if missing:
        summary = f'{known:.1f} known hours; {missing} course duration(s) unknown. A complete package schedule cannot be estimated.'
        return Pacing(known, missing, None, None, None, minimum, summary)
    if high is None:
        maximum = math.ceil(known / low)
        summary = f'About {known:.1f} hours; up to {maximum} week(s) at more than {low} hours per week.'
        return Pacing(known, 0, known, 1, maximum, None, summary)
    maximum = math.ceil(known / low) if low > 0 else None
    summary = (f'About {known:.1f} hours; approximately {minimum}-{maximum} weeks at {low}-{high} hours per week.'
               if maximum is not None else
               f'About {known:.1f} hours; at least {minimum} weeks at less than {high} hour per week, with no finite upper estimate.')
    return Pacing(known, 0, known, minimum, maximum, None, summary)


def _score(combination, preferences, overlap_cache, features):
    size = len(combination)
    relevance = sum(a.relevance for a in combination) / size
    fit = {'good': 1., 'stretch': 0.7, 'unknown': 0.5}
    skill = sum(fit[a.skill_fit] for a in combination) / size
    difficulties = [features[a.course.course_id][0] for a in combination]
    known = [level for level in difficulties if level is not None]
    target = preferences['difficulty_target']
    wanted = (target['beginner'] / size, target['intermediate'] / size, 0)
    difficulty_fit = (1 - sum(abs(known.count(level) / len(known) - wanted[level]) for level in range(3)) / 2) if known else 0.5
    difficulty_fit = (difficulty_fit * len(known) + 0.5 * (size - len(known))) / size
    pairs = list(itertools.combinations(range(size), 2))
    comparable = [(i, j) for i, j in pairs if difficulties[i] is not None and difficulties[j] is not None]
    progression = (sum(difficulties[i] <= difficulties[j] for i, j in comparable) + 0.5 * (len(pairs) - len(comparable))) / len(pairs)
    styles = [features[a.course.course_id][1] for a in combination]
    known_styles = [style for style in styles if style != 'unknown']
    wanted_application = preferences['learning_style_target']['application'] / size
    application = sum(1 if style == 'hands_on' else 0.5 if style == 'mixed' else 0 for style in known_styles)
    style_fit = 1 - abs(application / len(known_styles) - wanted_application) if known_styles else 0.5
    style_fit = (style_fit * len(known_styles) + 0.5 * (size - len(known_styles))) / size
    overlap = sum(overlap_cache.get(tuple(sorted((combination[i].course.course_id, combination[j].course.course_id))), 0.) for i, j in pairs) / len(pairs)
    components = {'relevance': relevance, 'skill_fit': skill, 'learning_style': style_fit,
                  'difficulty_mix': difficulty_fit, 'progression': progression, 'overlap_penalty': overlap}
    score = sum(WEIGHTS[key] * value * (-1 if key == 'overlap_penalty' else 1) for key, value in components.items())
    return score, components


@dataclass(frozen=True)
class PackageSelection:
    report: RetrievalReport
    selected: tuple[CandidateAssessment, ...]
    score: float | None
    components: dict
    warnings: tuple[str, ...]
    combinations_examined: int
    valid_combinations: int
    pacing: Pacing | None
    catalog_verification: dict | None = None

    def to_dict(self):
        return {
            'schema_version': 1, 'status': 'package_selected' if self.selected else 'no_feasible_package',
            'final_package_selected': bool(self.selected), 'course_source': 'local_catalog_only',
            'catalog': self.report.catalog, 'accepted_plan': self.report.accepted.to_dict(),
            'retrieval_provenance': {'embedding_model': self.report.embedding_model,
                                     'evaluation_model': self.report.evaluation_model, 'top_k': self.report.top_k},
            'courses': [
                {'section': asdict(section.section), 'assessment': asdict(assessment),
                 'estimated_learning_style': estimated_style(assessment.course)}
                for section, assessment in zip(self.report.sections, self.selected)
            ],
            'heuristic_score': self.score, 'score_components': self.components, 'weights': dict(WEIGHTS),
            'warnings': list(self.warnings), 'combinations_examined': self.combinations_examined,
            'valid_combinations': self.valid_combinations,
            'pacing': asdict(self.pacing) if self.pacing else None,
            'catalog_verification': self.catalog_verification,
        }


def select_package(report: RetrievalReport) -> PackageSelection:
    validate_report(report)
    gaps = tuple(f'{section.section.title}: {section.gap_reason}' for section in report.sections if not section.matches)
    if gaps:
        return PackageSelection(report, (), None, {}, gaps, 0, 0, None)
    pools = [tuple(sorted(section.matches, key=lambda a: a.course.course_id)) for section in report.sections]
    courses = {a.course.course_id: a.course for pool in pools for a in pool}
    overlap_cache = {tuple(sorted((left.course_id, right.course_id))): _overlap(left, right)
                     for left, right in itertools.combinations(courses.values(), 2)}
    urls = {key: canonical_course_url(course.course_url) for key, course in courses.items()}
    levels = {'BEGINNER': 0, 'INTERMEDIATE': 1, 'ADVANCED': 2}
    features = {key: (levels.get((course.difficulty or '').upper()), estimated_style(course)) for key, course in courses.items()}
    preferences = report.accepted.profile.preferences()
    best = None
    best_rank = None
    examined = valid = 0
    for combination in itertools.product(*pools):
        examined += 1
        ids = [a.course.course_id for a in combination]
        unique_urls = [urls[key] for key in ids if urls[key]]
        if len(set(ids)) != len(ids) or len(set(unique_urls)) != len(unique_urls):
            continue
        valid += 1
        score, components = _score(combination, preferences, overlap_cache, features)
        rank = (-round(score, 12), sum(a.course.hours is None for a in combination), tuple(ids))
        if best_rank is None or rank < best_rank:
            best_rank, best = rank, (combination, score, components)
    if best is None:
        return PackageSelection(report, (), None, {}, (
            'Every section has candidates, but no combination can fill all sections with distinct course IDs and URLs. Retrieve more candidates or revise the template.',
        ), examined, valid, None)
    combination, score, components = best
    warnings = ['Ranking weights, text overlap, and learning-style labels are heuristics. Prerequisite relationships have not been verified.']
    for assessment in combination:
        warnings.extend(f'{assessment.course.course_name}: {caution}' for caution in assessment.cautions)
        if assessment.skill_fit in ('unknown', 'stretch'):
            warnings.append(f'{assessment.course.course_name}: skill fit is {assessment.skill_fit}.')
        if (assessment.course.difficulty or '').upper() not in levels:
            warnings.append(f'{assessment.course.course_name}: difficulty is unknown.')
        if estimated_style(assessment.course) == 'unknown':
            warnings.append(f'{assessment.course.course_name}: learning style is unknown.')
    if components['progression'] < 1:
        warnings.append('Difficulty progression is imperfect or uncertain; template section order has been preserved.')
    if components['overlap_penalty'] > 0:
        warnings.append('Some selected course descriptions have substantial lexical overlap; review them for repeated content.')
    if components['difficulty_mix'] < 1 or components['learning_style'] < 1:
        warnings.append('The package does not exactly meet every difficulty/style preference.')
    pacing = pacing_for(tuple(a.course for a in combination), report.accepted.profile)
    return PackageSelection(report, combination, score, components, tuple(dict.fromkeys(warnings)), examined, valid, pacing)


def display_package(selection: PackageSelection, *, write=print):
    if not selection.selected:
        write('\nNo feasible complete package was selected from the supplied candidates.')
        for reason in selection.warnings:
            write('  ' + reason)
        return
    write('\nRecommended package: ' + selection.report.accepted.plan.template.title)
    write(f'{len(selection.selected)} distinct courses in template learning order.')
    if selection.catalog_verification:
        write('All selected courses verified against source catalog: ' + selection.catalog_verification['source_file'])
    for number, (section, assessment) in enumerate(zip(selection.report.sections, selection.selected), 1):
        course = assessment.course
        hours = f'{course.hours:.1f} hours' if course.hours is not None else 'Duration unknown'
        write(f'\n{number}. {section.section.title}: {course.course_name}')
        write(f'   {course.difficulty or "Difficulty unknown"} | {hours} | Skill fit: {assessment.skill_fit}')
        write('   Why: ' + assessment.reason)
        write('   URL: ' + (course.course_url or 'Not provided'))
    write('\nWorkload and pacing: ' + selection.pacing.summary)
    write(f'Compared {selection.valid_combinations} valid combinations out of {selection.combinations_examined}.')
    write('Selection favors relevance and skill fit, then style, difficulty mix, and progression, with a content-overlap penalty.')
    for warning in selection.warnings:
        write('Note: ' + warning)


def save_package(selection: PackageSelection, destination: Path):
    serialized = json.dumps(selection.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
    with Path(destination).open('x', encoding='utf-8') as file:
        file.write(serialized + '\n')
