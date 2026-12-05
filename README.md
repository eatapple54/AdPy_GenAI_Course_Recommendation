# GenAI Course Recommendation

Final project for **Advanced Python with AI**: recommend learning packages based on a learner's goals, experience, skills, preferences, and available time.

The project supports a validated learner profile, AI template planning and review, per-section course retrieval, and comparison of complete packages. Recommended packages contain **3 to 5 distinct courses from the local catalog**. Retrieval displays the final verified package directly. The terminal can also show intermediate candidates and reuse saved candidates without repeating AI calls. The Gradio interface supports the questionnaire, outline review, and verified recommendations.

## Quick start

Run commands from the project root. Requirements: Python 3.10 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/).

Install dependencies:

```powershell
uv sync --locked
```

Start the questionnaire:

```powershell
uv run scripts/main.py
```

On Windows, you can also use the project's Python directly after installation:

```powershell
.\.venv\Scripts\python.exe scripts/main.py
```

**The questionnaire requires no API key, model download, or prepared course index.** It displays your profile and initial learning preferences; it does not select courses yet.

## Run Gradio on Windows

From the project root, run:

```powershell
.\scripts\run_gradio.ps1
```

If PowerShell blocks local scripts, run `powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\run_gradio.ps1` to set the policy for that process.

Open `http://127.0.0.1:7860`. Supply `-Port 7861` to use another port. The launcher installs the locked `web` extra in `venv/`, separately from the CLI's `.venv/`. For live recommendations, use the project's existing `.env` or `env_vars.env` with `GEMINI_API_KEY` and `GEMINI_TEMPLATE_MODEL`. The generation model must support structured output and Google Search grounding. The bundled Gemini embedding index is reused.

Tell the chatbot what you want to learn and answer its follow-up questions. Reply **accept** to find courses, or ask to change the goal, course count, or outline focus before accepting. **New chat** starts a fresh conversation. Drafts live in the current session and are cleared when the service restarts. The wordmark comes from the [Fordham University homepage](https://www.fordham.edu/).

## Deploy Gradio

The same `Dockerfile` serves both platforms. It includes the source course workbook and prebuilt Gemini index. Supply these settings through the hosting platform:

| Setting | Value |
| --- | --- |
| `GEMINI_API_KEY` | Gemini API key |
| `GEMINI_TEMPLATE_MODEL` | Gemini generation model with structured output and Google Search grounding |
| `GRADIO_AUTH_USERNAME` | Username for the hosted app |
| `GRADIO_AUTH_PASSWORD` | Password for the hosted app |

The container requires both Gradio login settings because it listens on `0.0.0.0`. Its default port is `7860` and it honors the hosting platform's `PORT` when supplied. The unauthenticated `GET /healthz` returns HTTP 200 without making Gemini calls.

### Render

1. Connect the repository and branch containing these files as a new Blueprint in Render. The root `render.yaml` configures a Docker web service using the Free plan and `/healthz`.
2. Enter the four settings when prompted, deploy, and open the service's `onrender.com` URL. Sign in with your Gradio username and password.

See the [Render Blueprint reference](https://render.com/docs/blueprint-spec).

### AWS ECS Express Mode

1. Install Docker Desktop and AWS CLI v2, authenticate the CLI, and create a private ECR repository in the region where the service will run.
2. Build and push the image from PowerShell. Use a fresh tag for each release.

   ```powershell
   powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\push_gradio_ecr.ps1 -Region us-east-1 -Repository fordham-course-recommender -Tag v1
   ```

3. In ECS **Express mode**, choose the image from ECR and select or create the task execution and infrastructure roles. In **Additional configurations**, set container port `7860`, health check path `/healthz`, and architecture `X86_64`. Set the minimum and maximum task count to `1` for Gradio's in-memory queue and session state.
4. Add the four settings in the container configuration. Use AWS Secrets Manager references for `GEMINI_API_KEY` and `GRADIO_AUTH_PASSWORD` and grant the task execution role permission to read those secrets. Create the service, then use its Application URL and verify that `/healthz` returns HTTP 200.

See the [ECS Express Mode console guide](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/express-service-first-run.html).

## Current capabilities

| Component | Current behavior |
| --- | --- |
| Questionnaire | Collects and validates terminal answers |
| Learner profile | Stores structured answers and derives initial preference targets |
| Templates | Defines five four-section learning outlines; the AI planner can adapt them to 3-5 sections |
| AI planning and review, optional | Selects or researches an outline, supports revisions, and saves the accepted profile and template |
| Preprocessing | Cleans course catalogs and exports Parquet files |
| Embedding search | Builds model-specific indexes and ranks individual courses |
| Combined recommendation | Retrieves 5-10 candidates per section internally, selects and verifies a package, and shows the final result |
| Final package selection | Compares complete combinations, rejects duplicates, and displays a package with explanations and pacing |
| Web interface | Gradio chatbot for profile entry, outline approval, and verified course recommendations |

## Project structure

All Python source and tests are under `scripts/`.

```text
AdPy_GenAI_Course_Recommendation/
|-- data/
|   `-- fordham_course.xlsx
|-- scripts/
|   |-- main.py                         # Terminal entry point
|   |-- search_sections.py              # Recommend a package from an accepted plan
|   |-- select_package.py               # Select a package from saved candidates
|   |-- preprocessing.py                # Catalog import, cleaning, and export
|   |-- emb.py                          # Embedding generation and course search
|   |-- embeddingtest.ipynb             # Colab embedding experiment
|   |-- adpy_genai_course_recommendation/
|   |   |-- __init__.py                  # Installed command entry point
|   |   |-- profiles.py                  # Profile validation and preferences
|   |   |-- questionnaire.py             # Terminal questions and display
|   |   |-- templates.py                 # Five predefined learning outlines
|   |   |-- template_planner.py          # Optional AI planning service
|   |   |-- template_review.py           # Preview, revisions, and accepted-plan export
|   |   |-- section_retrieval.py         # Per-section candidates and AI assessment
|   |   |-- catalog_search.py            # Adapter for the local embedding index
|   |   |-- retrieval_cli.py             # Saved-plan and interactive retrieval entry points
|   |   |-- package_selection.py         # Combination scoring, validation, and pacing
|   |   `-- catalog_validation.py        # Verify recommendations against source catalogs
|   `-- tests/
|       |-- test_questionnaire.py
|       |-- test_template_planner.py
|       |-- test_regressions.py
|       |-- test_template_review.py
|       |-- test_section_retrieval.py
|       |-- test_package_selection.py
|       `-- test_catalog_validation.py
|-- .python-version
|-- pyproject.toml
|-- uv.lock
`-- README.md
```

The build backend uses `scripts/` as its module root. After installation, `uv run adpy-genai-course-recommendation` starts the same questionnaire.

## Terminal questionnaire and profile

The questionnaire follows the project questionnaire document, with an additional package-size choice:

| Question | Input | Required? |
| --- | --- | --- |
| Learning goal | Free text describing what you want to learn or do | Yes |
| About you | Switching fields, improving in your current field, exploring, learning for a class, or unsure | Yes |
| Relevant skills | Up to three distinct skill names; rate each as None, Beginner, Intermediate, or Advanced | No |
| Learning style | Mostly hands-on, balanced, or mostly concepts | Yes |
| Weekly time | Less than 1 hour, 1-2 hours, 3-5 hours, or more than 5 hours | Yes |
| Major | Free text | No |
| Package size | 3, 4, or 5 courses | Defaults to 4 |

Enter the displayed number for a choice. Press Enter to skip skills or major. Invalid answers are retried. Cancelling an incomplete questionnaire does not save partial answers.

The profile contains the goal, background, experience category, structured skill ratings, learning style, weekly time range, optional major, and course count. It also includes initial preference targets:

- Switching fields favors beginner courses; improving in the current field favors intermediate courses; other answers start balanced.
- When relevant skill ratings are provided, a majority of None/Beginner ratings favors beginner courses, while a majority of Intermediate/Advanced ratings favors intermediate courses. A tie remains balanced.
- Hands-on learning favors application courses; conceptual learning favors theoretical courses.
- Targets scale to the selected package size. For four courses, the mixes are 3+1, 2+2, or 1+3. Odd-sized balanced packages give the extra course to beginner/application content.
- Weekly time remains a range. Open-ended answers are not converted into invented exact values.

These are **soft preferences**, not guaranteed course allocations. Later selection must consider skills relevant to each section. Weekly availability supports pacing after course durations are known; it is not a maximum duration per course.

Display the final profile as JSON after the questions:

```powershell
uv run scripts/main.py --json
```

Save it to a new UTF-8 JSON file:

```powershell
uv run scripts/main.py --save-profile learner_profile.json
```

Existing profile files are not overwritten. Saving happens only when requested. The JSON includes the answers and derived preferences. `--json` still shows the interactive questions; it is not a silent batch interface.

View all options:

```powershell
uv run scripts/main.py --help
```

## Learning templates and optional AI planning

The five predefined templates each start with four ordered sections:

| Template | Sections |
| --- | --- |
| Workplace Productivity | AI assistants -> everyday prompting -> documents/presentations -> workflow automation |
| Marketing and Content | Marketing foundations -> copywriting -> AI visuals -> ethical review |
| Data Analytics | Analysis foundations -> data preparation -> exploration -> visualization/communication |
| RAG and Document Q&A | Embeddings/search -> retrieval pipeline -> Q&A application -> answer evaluation |
| AI Agents and Automation | Agent foundations -> tools/functions -> multi-agent workflows -> governance/risk |

Each section defines an objective, retrieval query, preferred difficulty, and learning style. Each template also records prerequisites and reference links. Print these definitions without an API call:

```powershell
uv run python scripts/adpy_genai_course_recommendation/templates.py
```

To enable AI planning, set these variables in your environment or a project-root `.env` file:

```dotenv
GEMINI_API_KEY=your_api_key
GEMINI_TEMPLATE_MODEL=your_supported_generation_model
```

`env_vars.env` is also supported. Choose a Gemini **generation** model supporting Google Search grounding and structured JSON output. The embedding model configured in `emb.py` serves a different purpose.

Explicitly request a template after completing the questionnaire:

```powershell
uv run scripts/main.py --plan-template
```

Use `--model MODEL_NAME` to override `GEMINI_TEMPLATE_MODEL`.

The planner first evaluates whether an existing template fits the learner's subject and goal. It returns a matching outline directly when the size fits, or adapts it to the requested course count. If no outline fits, it researches learning paths using Google Search grounding, then generates a structured custom outline. Custom research must return search-backed source links. Generated outlines are validated for the exact requested count and distinct section IDs and titles.

### Review and accept the outline

The terminal shows the template name, why it fits, assumed prerequisites, and each
section's objective, preferred difficulty, and learning style. It then offers:

1. Accept the outline.
2. Change your goal.
3. Change the course count (3 to 5).
4. Change the template direction, including a custom focus.
5. Redo all questionnaire answers.
6. Cancel without saving an accepted plan.

Template section titles are proposed learning topics, **not course names**.
External learning-path references inform the outline only; they are retained in
the saved plan as provenance and are not displayed as course recommendations.
Accepting the outline allows retrieval to find actual courses in the local catalog.

Changed answers trigger a new proposal; invalid or unchanged answers do not.
Changing the goal clears the old direction. Skill ratings remain unchanged unless
you redo the questionnaire, so review them when switching subjects. Revisions can
make additional AI requests.

After acceptance, the final profile and outline are saved together to
`accepted_plan.json` in the current directory. If that default name already exists,
the app uses `accepted_plan_1.json`, then the next available suffix. Specify a new
destination explicitly with:

```powershell
uv run scripts/main.py --plan-template --save-plan my_learning_plan.json
```

The accepted JSON contains a schema version, acceptance timestamp, the final
profile and derived preferences, the outline, its explanation, and any source or
grounding metadata. Its status is `accepted_outline_pending_catalog_retrieval`
and its course source is `local_catalog_only`.

Rejected drafts are not saved. Cancellation creates no accepted-plan file. With
`--plan-template --save-profile`, the separate profile file is saved only after
acceptance and contains the final revised answers. Explicit output files are never
overwritten. With `--plan-template --json`, the final JSON printed after review is
the accepted profile-and-outline bundle. Adding `--retrieve-courses` instead prints
the final package JSON after retrieval and selection.

**AI planning returns a proposed outline, not selected courses.** Web sources inform the learning sequence; recommendations stay within the local catalog. The section-retrieval stage below reports gaps rather than adding external courses. Source links and grounding metadata are retained for a future web renderer. Live planning uses the Gemini API; automated tests mock those requests.

## Retrieve and recommend a complete package

Prepare the local catalog and its embedding index first. These commands use the
Gemini embedding backend and require `GEMINI_API_KEY` for the embedding build:

```powershell
uv run scripts/preprocessing.py fordham_course.xlsx
uv run scripts/emb.py build fordham_course.xlsx --model gemini
```

Then recommend from an accepted plan without repeating the questionnaire or template
selection. Replace the input filename if you saved your plan under another name:

```powershell
uv run scripts/search_sections.py accepted_plan.json --save-package recommended_package.json
```

Or run the questionnaire, review a template, and receive the final package in one run:

```powershell
uv run scripts/main.py --plan-template --retrieve-courses --save-package recommended_package.json
```

After acceptance, both commands retrieve candidates internally, select a distinct
course combination, verify it against the source catalog, and display only the
final package by default. No intermediate candidate file or separate selection
command is needed. The internal candidate pool defaults to 5 per section and can
be changed with `--top-k` (5 to 10).

A waiting message appears immediately before retrieval starts. In JSON mode it
goes to stderr, keeping the final package JSON separate from status messages.

To also inspect the per-section candidates, add `--show-candidates`:

```powershell
uv run scripts/main.py --plan-template --retrieve-courses --show-candidates
uv run scripts/search_sections.py accepted_plan.json --show-candidates
```

Candidate display and saving are independent. `--save-candidates FILE` works with
both commands, while the saved-plan command also retains `--save-results FILE` as
an alias. These flags save the intermediate retrieval report without showing it.
`--save-package FILE` saves the final result. Neither export is required. Output
files must have different names and must not already exist. `--catalog-file PATH`
can specify the source catalog used for final membership verification.

`--json` prints the final package JSON and cannot be combined with
`--show-candidates`. In the questionnaire route, interactive questions and outline
review still appear before the result. If no complete package can be formed, the
command displays the coverage/uniqueness problem and exits with status 2.

Both routes use `GEMINI_TEMPLATE_MODEL` (or `--model`) for candidate assessment.
`--embedding-model` selects the backend used to build the index; it defaults to
`gemini`. Add `--catalog FILE_NAME` to search another indexed local catalog. For a
MiniLM index, use:

```powershell
uv run --extra local scripts/search_sections.py accepted_plan.json --embedding-model minilm
```

Assessment still requires the Gemini API. For every section, the service:

1. Combines the section query and objective with the learner's goal and optional major.
2. Retrieves the top 5-10 local courses, loading the index once per run.
3. Asks AI to assess content relevance and skill suitability from catalog evidence.
4. Excludes unrelated courses and courses judged too advanced; uncertain prerequisites are shown as cautions.
5. Compares valid combinations and verifies the final courses against the source catalog.
6. Displays the final package with difficulty, hours, links, and match explanations; candidate lists are optional.

Difficulty and learning style remain preferences. Weekly availability does not
filter out longer courses. Missing durations display as unknown. Relevance scores
are heuristic AI estimates, not calibrated probabilities. Course IDs, titles,
hours, URLs, and evidence come from the local index; assessments cannot introduce
external courses or replace that metadata.

If no retrieved course qualifies, the section displays a coverage gap. This means
there was no suitable match in the retrieved pool, not proof that none exists
elsewhere in the catalog. Invalid or incomplete AI assessments fail explicitly.

The optional candidate JSON report retains the accepted plan, queries, eligible matches,
rejected candidates and explanations, model/catalog identifiers, and coverage gaps.
Use a new output filename; existing files are not overwritten. A retrieval failure
does not remove the previously saved accepted outline.

The same course may be a candidate for more than one section. The combined command
automatically chooses a distinct-course package and estimates pacing. The
standalone selector below remains available for reusing a saved candidate report.

## Select the final course package

To rerun selection from previously saved section candidates without new AI calls, run:

```powershell
uv run python scripts/select_package.py section_candidates.json --save-package recommended_package.json
```

Or use the Windows project interpreter directly:

```powershell
.\.venv\Scripts\python.exe scripts/select_package.py section_candidates.json --save-package recommended_package.json
```

This stage does not read `.env`, make API calls, or require a new embedding search.
It validates the saved report and compares all eligible combinations, choosing
one course per section in the accepted template's learning order. With at most
10 candidates in each of 5 sections, there are at most 100,000 combinations.
Repeated course IDs or equivalent URLs (ignoring fragments and common tracking
parameters) invalidate a combination. Unrelated or too-advanced candidates remain
excluded. If a section has no eligible candidates or no distinct-course assignment
exists, the selector reports the gap instead of returning a partial package.

Before displaying or saving a successful recommendation, the command reloads the
source catalog from `data/<catalog filename recorded in the report>` and verifies
every selected course ID and its title, URL, description, difficulty, provider, and
duration. It rejects missing courses or stale/changed metadata; a saved report's
`local_catalog_only` label alone is not treated as proof. Rebuild embeddings and
retrieve candidates again if the source catalog has changed. For a relocated
catalog, supply `--catalog-file PATH_TO_SOURCE_CSV_OR_EXCEL`. There is no command-line
option to bypass this check.

The initial, adjustable-in-code ranking uses these weights:

| Component | Weight | Evidence |
| --- | --- | --- |
| Section relevance | 55% | Saved AI relevance assessments |
| Skill suitability | 20% | Saved good/stretch/unknown assessments |
| Learning-style mix | 10% | Practical/conceptual keyword cues in course text |
| Difficulty mix | 10% | Catalog difficulty compared with profile preferences |
| Difficulty progression | 5% | Earlier/later course difficulty in template order |
| Content-overlap penalty | Up to 15 percentage points | Substantial shared description vocabulary |

These are heuristic ranking rules, not probabilities or validated learning-outcome
measurements. Missing difficulty and style evidence receive neutral scores and
cautions. Learning style is estimated, and overlap detection currently uses
English words; shared terminology alone is not enough to trigger the penalty.
Template order is preserved even when the available courses do not form a perfect
difficulty progression. Full prerequisite relationships are not verified.

The terminal displays course names, section assignments, difficulty, durations,
links, match explanations, warnings, and a workload/pacing estimate. Weekly-time
ranges remain ranges. For less than one hour per week, the estimate has no finite
upper bound; more than five hours produces an upper completion-time estimate rather than
assuming an exact rate. If any duration is missing, only known workload is summed
and the total duration and complete schedule remain unknown. Instructor hours are
not silently substituted for missing average learning hours.

Use `--json` to print only the result JSON. `--save-package` writes a new file and
never overwrites an existing one. Successful selection exits with status 0;
infeasibility exits with status 2 and can still save the coverage-gap result. Invalid
input or file errors exit with status 1.

The JSON includes selected courses, the accepted profile/template, retrieval
provenance, score components and weights, combination counts, cautions, and pacing.
Successful command output also includes the verified source filename, its SHA-256
hash, and verified course IDs. This checks membership in your current source file;
it does not check live enrollment availability. The terminal and Gradio interfaces
use the same package selection and verification services.

## Course catalog and preprocessing

The included `data/fordham_course.xlsx` workbook contains **1,619 records and 25 columns** in the `Catalog_Python` sheet. Fields include descriptions, skills, difficulty, hours, ratings, providers, languages, and URLs.

Place CSV or Excel catalogs in `data/`. Pass filenames relative to that folder; quote filenames containing spaces. Excel import reads the first worksheet. `Course Name` is required; expected optional columns are created when missing.

```powershell
uv run scripts/preprocessing.py fordham_course.xlsx
```

Multiple catalogs can be processed together when each file exists:

```powershell
uv run scripts/preprocessing.py fordham_course.xlsx another_catalog.csv
```

Preprocessing normalizes column names and text, removes untitled and duplicate rows, coerces invalid numeric metadata to missing values, normalizes difficulty labels, and generates missing course IDs. Conflicting IDs within one catalog raise an error. Skills and languages become sorted, case-normalized lists.

The output includes `skills`, `course_languages`, `subtitle_languages`, `translated_languages`, and `embedding_text`. Embedding text combines the course title, domain, sub-domain, skills, and description. Original metadata columns are retained.

The included workbook produces:

```text
data/processed/fordham_course.xlsx_clean.parquet
```

The terminal reports imported and retained counts and the absolute saved-file path. Source workbooks remain unchanged. Output names retain source extensions so `catalog.csv` and `catalog.xlsx` do not overwrite each other. Rebuild older outputs created without that extension.

Python usage from the project root:

```python
from scripts.preprocessing import data_import, preprocess_data

catalogs = data_import(["fordham_course.xlsx"])
courses = preprocess_data(catalogs)["fordham_course.xlsx"]
print(courses[["course_id", "course_name", "embedding_text"]].head())
```

These functions return DataFrames in memory; the preprocessing CLI performs the Parquet export.

## Build and search course embeddings

Run preprocessing first. The configured embedding backends are `gemini`, `gemma`, and `minilm`; list them with:

```powershell
uv run scripts/emb.py models
```

For Gemini embeddings, set `GEMINI_API_KEY`, then build and search with the same model:

```powershell
uv run scripts/emb.py build fordham_course.xlsx --model gemini
uv run scripts/emb.py search "machine learning with Python" --model gemini --k 5
```

For local models, install the optional dependencies and keep the extra enabled when running:

```powershell
uv sync --locked --extra local
uv run --extra local scripts/emb.py build fordham_course.xlsx --model minilm
uv run --extra local scripts/emb.py search "machine learning with Python" --model minilm --k 5
```

Local model weights download on first use. Replace `minilm` with `gemma` to use the other configured local model. Local model/library compatibility and resource requirements must be checked in the target environment.

Search supports difficulty and individual-course duration filters:

```powershell
uv run scripts/emb.py search "AI foundations" --model gemini --difficulty BEGINNER --max-hours 5
```

`--max-hours` filters average course hours; it does not represent weekly availability. Missing durations are excluded when this filter is used. Hour limits must be finite and non-negative. Empty catalogs are rejected before contacting an embedding provider.

Indexes are saved under `data/embeddings/` as a vector matrix, metadata Parquet file, and model-info JSON file for each catalog/model. For example, `fordham_course.xlsx__minilm_vectors.npy`.

Compare results from models whose indexes have already been built:

```powershell
uv run --extra local scripts/emb.py compare-models "financial analysis" --k 5
```

## Validation

Run the tests from the project root without live API calls or model downloads:

```powershell
uv run python -m unittest discover -s scripts/tests -v
```

The tests cover questionnaire validation, profile preferences, terminal profile saving, template adaptation and web-evidence handling, outline revisions and acceptance, cancellation and accepted-plan saving, per-section retrieval and assessment, package comparisons, duplicate rejection, coverage gaps, workload/pacing bounds, saved-report integrity, numeric cleaning, Parquet/index round-trips, filename collisions, empty embedding input, and hour filters.

## End-to-end workflow and next stage

1. Build the learner profile from the questionnaire.
2. Select or generate a template with 3-5 sections, review it, and save the accepted outline with its profile.
3. Retrieve top-k local-catalog candidates separately for every section.
4. Check relevance, prerequisites, difficulty, learning style, and catalog coverage.
5. Compare combinations, reject repeated courses, and penalize substantial content overlap.
6. Display the chosen package, explanations, estimated hours, and weekly pacing in the terminal.

Steps 1-6 are connected in the questionnaire/planning/recommendation command, with
optional candidate display and exports. A saved-candidate selector is also available.
Gradio also connects profile entry, outline review, and verified recommendations.
The next stage is to evaluate recommendations against representative learner
profiles and refine scoring.

## Current limitations

- Ranking quality has not been evaluated against learner/reviewer judgments.
- Templates have initial catalog-title coverage checks. Runtime section assessment uses catalog evidence, but does not establish current enrollment availability or complete prerequisite coverage.
- Learning-style labels and content-overlap scores are estimates from course text, not verified annotations or semantic redundancy measures.
- Some courses lack average learning hours. Both catalog duration fields are preserved, and their meanings must be confirmed before choosing a fallback for pacing estimates.
- Text-encoding repair is best effort. Cross-catalog deduplication is not implemented.
- Legacy `.xls` input may require an additional reader such as `xlrd`, which is not declared.
- Live model behavior, access, and deployment resource requirements still need verification; passing mocked tests does not verify a live AI response.
