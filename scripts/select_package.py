"""Select a complete package from saved section candidates without API calls."""

import argparse
import json
from pathlib import Path

if __package__:
    from .adpy_genai_course_recommendation.catalog_validation import verify_package_catalog
    from .adpy_genai_course_recommendation.package_selection import load_candidate_report, select_package, display_package, save_package
else:
    from adpy_genai_course_recommendation.catalog_validation import verify_package_catalog
    from adpy_genai_course_recommendation.package_selection import load_candidate_report, select_package, display_package, save_package


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidates', type=Path, help='Saved section_candidates.json report.')
    parser.add_argument('--save-package', type=Path, help='Save the selected package or coverage-gap result to a new JSON file.')
    parser.add_argument('--json', action='store_true', help='Print JSON instead of the readable summary.')
    parser.add_argument('--catalog-file', type=Path, help='Source CSV/Excel catalog; defaults to data/<catalog recorded in the candidate report>.')
    args = parser.parse_args(argv)
    if args.save_package and (args.save_package.exists() or not args.save_package.parent.is_dir()):
        parser.error('Choose a new output file in an existing directory.')
    try:
        result = select_package(load_candidate_report(args.candidates))
        result = verify_package_catalog(result, catalog_file=args.catalog_file)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        else:
            display_package(result)
        if args.save_package:
            save_package(result, args.save_package)
            if not args.json:
                print(f'Result saved to {args.save_package}')
    except (OSError, ValueError) as error:
        parser.exit(1, f'Could not select a package: {error}\n')
    if not result.selected:
        parser.exit(2)


if __name__ == '__main__':
    main()
