"""Run section retrieval from an accepted outline or the interactive workflow."""

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path


def show_waiting_message(*, as_json=False):
    print(
        '\nSearching your catalog and evaluating course matches. Please wait; this may take a few minutes...',
        file=sys.stderr if as_json else sys.stdout,
        flush=True,
    )


def retrieve_from_catalog(accepted, *, catalog, embedding_model, model, api_key, top_k=5, write=print):
    from google import genai
    from .catalog_search import CatalogSearch
    from .section_retrieval import retrieve_sections, evaluate_with_ai

    try:
        from scripts import emb
    except ModuleNotFoundError as error:
        if error.name != 'scripts':
            raise
        import emb

    write(f'Loading {embedding_model} index for {catalog}...')
    vectors, metadata = emb.load_index(catalog, embedding_model)
    search = CatalogSearch(vectors, metadata, search_courses=emb.search_courses, model_key=embedding_model)
    with genai.Client(api_key=api_key) as client:
        def evaluate(profile, section, courses):
            write(f'Assessing {len(courses)} candidates for {section.title}...')
            return evaluate_with_ai(profile, section, courses, client=client, model=model)
        return retrieve_sections(
            accepted, search=search, evaluate=evaluate, catalog=catalog,
            embedding_model=embedding_model, evaluation_model=model, top_k=top_k,
        )


def finish_recommendation(report, *, show_candidates=False, save_candidates=None,
                          save_package_to=None, catalog_file=None, as_json=False, write=print):
    """Select and verify directly from retrieval output; no intermediate file needed."""
    from .section_retrieval import display_candidates, save_report
    from .package_selection import select_package, display_package, save_package
    from .catalog_validation import verify_package_catalog

    if save_candidates:
        save_report(report, save_candidates)
        if not as_json:
            write(f'Candidate report saved to {save_candidates}')
    result = verify_package_catalog(select_package(report), catalog_file=catalog_file)
    if save_package_to:
        save_package(result, save_package_to)
    if show_candidates:
        display_candidates(report, write=write)
    if as_json:
        write(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
    else:
        display_package(result, write=write)
        if save_package_to:
            write(f'Package result saved to {save_package_to}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='Retrieve local candidates and display the final catalog-verified course package.')
    parser.add_argument('accepted_plan', type=Path, help='Accepted profile-and-template JSON file.')
    parser.add_argument('--catalog', default='fordham_course.xlsx')
    parser.add_argument('--embedding-model', choices=('gemini', 'gemma', 'minilm'), default='gemini')
    parser.add_argument('--model', help='Gemini generation model for course assessment.')
    parser.add_argument('--top-k', type=int, choices=range(5, 11), default=5)
    parser.add_argument('--show-candidates', action='store_true', help='Also display the per-section candidate lists; hidden by default.')
    parser.add_argument('--save-results', '--save-candidates', dest='save_results', type=Path, help='Optionally save the intermediate candidate report.')
    parser.add_argument('--save-package', type=Path, help='Save the final package or infeasibility result to a new JSON file.')
    parser.add_argument('--catalog-file', type=Path, help='Source catalog for final verification; defaults to data/<catalog name>.')
    parser.add_argument('--json', action='store_true', help='Print final package JSON instead of the readable summary.')
    args = parser.parse_args(argv)
    destinations = [path for path in (args.save_results, args.save_package) if path]
    for destination in destinations:
        if destination.exists() or not destination.parent.is_dir():
            parser.error('Choose a new output file in an existing directory.')
    if len({path.resolve() for path in destinations}) != len(destinations):
        parser.error('Candidate and package output files must use different paths.')
    if args.json and args.show_candidates:
        parser.error('--show-candidates cannot be combined with --json.')

    from dotenv import load_dotenv
    from google.genai import errors
    from .template_review import load_accepted_plan

    project_root = Path(__file__).resolve().parents[2]
    for filename in ('env_vars.env', '.env'):
        load_dotenv(project_root / filename)
    model = args.model or os.getenv('GEMINI_TEMPLATE_MODEL')
    key = os.getenv('GEMINI_API_KEY')
    if not key or not model:
        parser.error('Set GEMINI_API_KEY and --model or GEMINI_TEMPLATE_MODEL for candidate assessment.')
    try:
        accepted = load_accepted_plan(args.accepted_plan)
        show_waiting_message(as_json=args.json)
        with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
            report = retrieve_from_catalog(
                accepted, catalog=args.catalog, embedding_model=args.embedding_model,
                model=model, api_key=key, top_k=args.top_k,
                write=print if args.show_candidates else lambda _: None,
            )
        result = finish_recommendation(
            report, show_candidates=args.show_candidates, save_candidates=args.save_results,
            save_package_to=args.save_package, catalog_file=args.catalog_file, as_json=args.json,
        )
    except (OSError, ValueError, errors.APIError, RuntimeError) as error:
        parser.exit(1, f'Could not prepare a course package: {error}\n')
    except KeyboardInterrupt:
        parser.exit(1, '\nRecommendation cancelled.\n')
    if not result.selected:
        parser.exit(2)
