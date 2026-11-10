# This script embeds course information and stores the vectors with course metadata.
# It supports three embedding models (see MODELS below); each model's vectors are saved in separate files.
#
# Usage (from the project root):
#   uv run scripts/preprocessing.py fordham_course.xlsx                                  (saves the cleaned file first)
#   uv run scripts/emb.py build fordham_course.xlsx                                      (default model: Gemini)
#   uv run scripts/emb.py build fordham_course.xlsx --model all                          (all three models)
#   uv run scripts/emb.py search "machine learning with python" --model minilm --k 10
#   uv run scripts/emb.py compare-models "financial modeling and investment analysis" --k 5
#   uv run scripts/emb.py models                                                         (list the models)

import json                                      ## reading and writing the small info file saved with each index
import os                                        ## file paths and environment variables
import time                                      ## timing the progress bar and waiting between retries

import numpy as np                               ## vector math (matrices, normalizing, dot products)
import pandas as pd                              ## course tables (DataFrames) and parquet files
import typer                                     ## command-line app and printing
from dotenv import load_dotenv                   ## reads API keys / tokens from env_vars.env / .env
from google import genai                         ## Gemini client
from google.genai import errors, types           ## Gemini error classes and request settings

# Works both when run directly (uv run scripts/emb.py) and when imported (from scripts.emb import ...)
try:                                                                    ## try the import used when running from the project root as a package
    from scripts.preprocessing import clean_path, project_dir, data_dir  ## path helpers from preprocessing.py
except ImportError:                                                     ## if that fails, we were run directly from scripts/
    from preprocessing import clean_path, project_dir, data_dir         ## same helpers, imported as a sibling file


# The three supported models. Short name -> details.
# 'gemini' models are called through the Gemini API; 'local' models are downloaded and run on this machine.
MODELS = {
    'gemini': {'name': 'gemini-embedding-001',                   ## Google's API model (needs GEMINI_API_KEY)
               'provider': 'gemini',
               'about': 'Gemini API, 768 dims, reads ~2K tokens. Main model.'},
    'gemma':  {'name': 'google/embeddinggemma-2',                ## Google's open model (Apache 2.0: no sign-up or token needed)
               'provider': 'local',
               'query_prompt': 'SearchQuery',                    ## built-in instruction for search queries (from the model card)
               'doc_prompt': 'Document',                         ## built-in instruction for documents (courses)
               'load_kwargs': {'config_kwargs': {'vision_config': None, 'audio_config': None}},   ## text-only (270M): skip the image and audio parts to save memory
               'about': 'EmbeddingGemma 2, open model from Google, 768 dims, text-only setup. Runs locally, no API.'},
    'minilm': {'name': 'sentence-transformers/all-MiniLM-L6-v2', ## small, fast open model (no sign-up needed)
               'provider': 'local',
               'about': 'Small open model, 384 dims, reads only ~256 tokens. Runs locally, no API.'},
}
DEFAULT_MODEL = 'gemini'                         ## used when --model is not given

DIM = 768                                        ## Gemini vector size: smaller than its default 3072, little quality loss
BATCH_SIZE = 50                                  ## texts per Gemini request, and per progress-bar step for local models
MAX_RETRIES = 5                                  ## how many times to try one Gemini batch before giving up
RETRYABLE = {429, 500, 502, 503, 504}            ## rate limit and server errors; anything else fails right away

embeddings_dir = os.path.join(data_dir, 'embeddings')   ## folder where vectors and metadata are saved

# Metadata kept next to the vectors. Row i of the metadata belongs to row i of the vector matrix.
META_COLUMNS = ['course_id', 'course_name', 'university_industry_partner_name', 'difficulty_level',  ## columns saved with the vectors
                'avg_total_learning_hours', 'course_rating', 'course_url',                          ## (used for filters and display)
                'course_languages', 'skills', 'embedding_text']

app = typer.Typer(help = 'Embed course catalogs with Gemini or local models and search them.')   ## the CLI app


# Look up a model by short name ('gemini', 'gemma', 'minilm') and stop with a clear message if it is unknown.
def get_model(key: str) -> dict:

    if key not in MODELS:                                        ## unknown short name
        raise typer.BadParameter(f'Unknown model {key!r}. Choose from: {", ".join(MODELS)}')

    return MODELS[key]                                           ## its name, provider and description


# Load API keys and tokens from env_vars.env or .env in the project root (GEMINI_API_KEY, HF_TOKEN).
def load_env() -> None:

    for env_file in ('env_vars.env', '.env'):                   ## check both possible key files
        load_dotenv(os.path.join(project_dir, env_file))         ## load its variables (does nothing if the file is missing)


# Create a Gemini client using the API key from env_vars.env or .env in the project root.
def get_client() -> genai.Client:

    load_env()                                                   ## make sure the key file has been read

    api_key = os.getenv('GEMINI_API_KEY')                        ## read the key from the environment

    if api_key is None:                                          ## stop with a clear message if no key was found
        raise RuntimeError('GEMINI_API_KEY not found. Add it to env_vars.env or .env in the project root.')

    return genai.Client(api_key = api_key)                       ## connected Gemini client


# Show one progress line that updates in place, e.g.
#   Embedding [████████████░░░░░░░░░░░░░░░░░░]  650/1619  40%  elapsed 0:52  left 1:17
# '\r' moves back to the start of the line, so each update replaces the last one.
def show_progress(done: int, total: int, started: float, width: int = 30, label: str = 'Embedding') -> None:   ## label: word shown before the bar (tagging.py uses 'Tagging')

    filled = int(width * done / total)                           ## how many bar blocks to fill
    bar = '█' * filled + '░' * (width - filled)                  ## filled part + empty part

    elapsed = time.time() - started                              ## seconds since embedding started
    left = elapsed / done * (total - done)                       ## estimated seconds left, at the current speed

    def clock(seconds: float) -> str:                            ## turn seconds into m:ss
        return f'{int(seconds // 60)}:{int(seconds % 60):02d}'   ## e.g. 77 -> 1:17

    ## \r returns to the line start; done is right-aligned so the line keeps the same width; nl=False stays on the line
    typer.echo(f'\r{label} [{bar}] {done:>{len(str(total))}}/{total}  {done / total:>4.0%}  '
               f'elapsed {clock(elapsed)}  left {clock(left)}  ', nl = False)

    if done == total:                                            ## when finished...
        typer.echo()                                             ## ...end the line so later output starts fresh


# Gemini: turn texts into vectors through the API, in batches, retrying on rate-limit and server errors.
def embed_gemini(texts: list[str], model_name: str, kind: str, verbose: bool) -> list:

    client = get_client()                                        ## connect to Gemini
    task_type = 'RETRIEVAL_QUERY' if kind == 'query' else 'RETRIEVAL_DOCUMENT'   ## Gemini embeds questions and courses slightly differently
    vectors = []                                                 ## collects one vector per text
    started = time.time()                                        ## start time, for the progress bar

    for start in range(0, len(texts), BATCH_SIZE):               ## step through the texts one batch at a time

        batch = texts[start:start + BATCH_SIZE]                  ## the texts for this request

        # Retry with increasing waits only on rate-limit or server errors.
        # Other errors (bad API key, bad request) are raised right away, since retrying will not fix them.
        for attempt in range(MAX_RETRIES):                       ## up to MAX_RETRIES tries for this batch
            try:
                result = client.models.embed_content(            ## send the batch to Gemini
                    model = model_name,                          ## which embedding model
                    contents = batch,                            ## the texts to embed
                    config = types.EmbedContentConfig(task_type = task_type, output_dimensionality = DIM),  ## document vs query, and vector size
                )
                break                                            ## success: stop retrying

            except errors.APIError as err:                       ## Gemini returned an error
                if err.code not in RETRYABLE:                    ## not a rate limit or server error...
                    raise                                        ## ...so fail now (retrying will not help)

                wait = 5 * 2 ** attempt                          ## wait 5, 10, 20, 40, 80 seconds
                # Start on a new line so the message does not overwrite the progress bar
                typer.echo(f'\nBatch at {start} failed (error {err.code}); retrying in {wait}s', err = True)  ## tell the user
                time.sleep(wait)                                 ## pause before the next try

        else:                                                    ## runs only if every try failed (no break)
            raise RuntimeError(f'Batch at {start} failed after {MAX_RETRIES} tries.')

        vectors.extend(emb.values for emb in result.embeddings)  ## add this batch's vectors to the list

        if verbose:                                              ## only show progress when asked (not for search queries)
            show_progress(len(vectors), len(texts), started)     ## update the progress bar

    return vectors                                               ## one vector per text


_local_models = {}                                               ## loaded local models, so each is downloaded/loaded only once per run


# Local: turn texts into vectors with a sentence-transformers model running on this machine (no API calls).
def embed_local(texts: list[str], settings: dict, kind: str, verbose: bool) -> list:

    try:
        from sentence_transformers import SentenceTransformer    ## imported here so Gemini-only users do not need this large package
    except ImportError:                                          ## package not installed
        raise RuntimeError('Local models need sentence-transformers. Install it with: uv sync --extra local')

    model_name = settings['name']                                ## e.g. google/embeddinggemma-2

    if model_name not in _local_models:                          ## first use in this run
        load_env()                                               ## loads HF_TOKEN if set (only needed for gated models)
        typer.echo(f'Loading {model_name} (downloads on first use)...')   ## the first download can take a minute
        try:
            _local_models[model_name] = SentenceTransformer(model_name, **settings.get('load_kwargs', {}))   ## load with model-specific options (e.g. text-only)
        except (TypeError, ValueError) as err:                   ## options not supported by this library version...
            typer.echo(f'Could not use the smaller setup ({err}); loading the full model instead.', err = True)
            _local_models[model_name] = SentenceTransformer(model_name)   ## ...so load the full model

    model = _local_models[model_name]                            ## the loaded model
    prompt = settings.get('query_prompt' if kind == 'query' else 'doc_prompt')   ## the model's instruction for this kind of text, if it has one

    def encode(batch):                                           ## embeds one chunk of texts
        if prompt:                                               ## models with named prompts (EmbeddingGemma 2)
            return model.encode(batch, prompt_name = prompt, convert_to_numpy = True)
        return model.encode(batch, convert_to_numpy = True)      ## models without prompts (MiniLM)

    vectors = []                                                 ## collects one vector per text
    started = time.time()                                        ## start time, for the progress bar

    for start in range(0, len(texts), BATCH_SIZE):               ## step through the texts in chunks, so the progress bar can update
        batch = texts[start:start + BATCH_SIZE]                  ## the texts for this chunk
        vectors.extend(encode(batch))                            ## embed the chunk on this machine

        if verbose:                                              ## only show progress when asked
            show_progress(len(vectors), len(texts), started)     ## update the progress bar

    return vectors                                               ## one vector per text


# Turn a list of texts into a matrix of unit-length vectors (one row per text), with the chosen model.
# kind='document' for courses, 'query' for student questions.
def embed_texts(texts: list[str], model_key: str = DEFAULT_MODEL, kind: str = 'document', verbose: bool = True) -> np.ndarray:

    model = get_model(model_key)                                 ## name and provider for this model

    if not texts:
        raise ValueError('Cannot embed an empty catalog or text list; provide at least one text.')

    if model['provider'] == 'gemini':                            ## API model
        vectors = embed_gemini(texts, model['name'], kind, verbose)
    else:                                                        ## local model
        vectors = embed_local(texts, model, kind, verbose)

    arr = np.array(vectors, dtype = np.float32)                  ## list of vectors -> matrix (one row per text)

    # Scale each vector to length 1, so a dot product equals cosine similarity (the same for every model).
    arr /= np.linalg.norm(arr, axis = 1, keepdims = True)        ## divide each row by its length

    return arr                                                   ## the finished vectors


# Keep the source extension so catalogs with the same stem have separate indexes.
def index_paths(file_name: str, model_key: str) -> tuple[str, str, str]:

    catalog_name = os.path.basename(file_name)
    base = os.path.join(embeddings_dir, f'{catalog_name}__{model_key}')

    return f'{base}_vectors.npy', f'{base}_meta.parquet', f'{base}_info.json'   ## vectors, metadata, and model info


# Save vectors, metadata and model info for one catalog and model.
def save_index(file_name: str, model_key: str, vectors: np.ndarray, courses: pd.DataFrame) -> None:

    os.makedirs(embeddings_dir, exist_ok = True)                 ## create the embeddings folder if needed

    vectors_path, meta_path, info_path = index_paths(file_name, model_key)   ## get the file paths

    np.save(vectors_path, vectors)                               ## save the vector matrix
    courses[META_COLUMNS].reset_index(drop = True).to_parquet(meta_path, index = False)  ## save the matching course info, same row order

    info = {'model_key': model_key,                              ## record which model built these vectors...
            'model_name': get_model(model_key)['name'],
            'dim': int(vectors.shape[1]),                        ## ...their size...
            'courses': int(vectors.shape[0]),                    ## ...how many...
            'built': time.strftime('%Y-%m-%d %H:%M')}            ## ...and when
    with open(info_path, 'w') as f:                              ## write the info file
        json.dump(info, f, indent = 2)


# Load vectors and metadata for one catalog and model, checking they belong together.
def load_index(file_name: str, model_key: str = DEFAULT_MODEL) -> tuple[np.ndarray, pd.DataFrame]:

    get_model(model_key)                                         ## stop early if the model name is unknown
    vectors_path, meta_path, info_path = index_paths(file_name, model_key)   ## get the file paths

    if not all(os.path.exists(p) for p in (vectors_path, meta_path, info_path)):   ## stop if build has not been run for this model
        raise FileNotFoundError(f'No {model_key} embeddings for {file_name}. Run: uv run scripts/emb.py build {file_name} --model {model_key}')

    vectors = np.load(vectors_path)                              ## load the vector matrix
    meta = pd.read_parquet(meta_path)                            ## load the course info
    with open(info_path) as f:                                   ## load the model info
        info = json.load(f)

    if len(vectors) != len(meta):                                ## rows must line up one-to-one
        raise ValueError(f'{file_name}: {len(vectors)} vectors but {len(meta)} metadata rows. Rebuild the embeddings.')

    # The query will be embedded with the current settings for this model, so the saved vectors must match them.
    if info['model_name'] != get_model(model_key)['name'] or vectors.shape[1] != info['dim']:
        raise ValueError(f'{file_name}: saved {model_key} vectors were built with different settings. Rebuild with --model {model_key}.')

    return vectors, meta                                         ## ready for searching


# Rank courses by similarity to a query, with optional difficulty and hours filters.
# The query is embedded with the same model as the saved course vectors.
def search_courses(query: str, vectors: np.ndarray, meta: pd.DataFrame, model_key: str = DEFAULT_MODEL,
                   k: int = 5, difficulty: str | None = None, max_hours: float | None = None) -> pd.DataFrame:

    if max_hours is not None and (not np.isfinite(max_hours) or max_hours < 0):
        raise ValueError('max_hours must be a finite, non-negative number.')

    q = embed_texts([query], model_key, kind = 'query', verbose = False)[0]   ## embed the student's query as one vector

    if q.shape[0] != vectors.shape[1]:                           ## safety check: query and courses must come from the same model
        raise ValueError(f'Query vector size {q.shape[0]} does not match course vectors {vectors.shape[1]}.')

    results = meta.copy()                                        ## copy so the loaded metadata is not changed
    results['score'] = vectors @ q                               ## similarity of every course to the query (cosine, since vectors are unit length)

    if difficulty:                                               ## keep only the chosen level (courses with no level are dropped)
        results = results[results['difficulty_level'].eq(difficulty.upper()).fillna(False)]

    if max_hours is not None:                                    ## zero is also an explicit hour limit
        results = results[results['avg_total_learning_hours'].le(max_hours).fillna(False)]

    return results.sort_values('score', ascending = False).head(k)   ## best matches first, top k only


@app.command()                                                   ## registers the models command
def models():
    """List the available embedding models."""

    for key, model in MODELS.items():                            ## each model
        default = '  (default)' if key == DEFAULT_MODEL else ''  ## mark the default
        typer.echo(f'{key:<8} {model["name"]}{default}\n         {model["about"]}')   ## short name, full name, description


@app.command()                                                   ## registers the build command
def build(file_names: list[str] = typer.Argument(..., help = 'Names of CSV or Excel files inside the data folder.'),
          model: str = typer.Option(DEFAULT_MODEL, help = 'gemini, gemma, minilm, or all.')):   ## which model(s) to build
    """Embed every course from the cleaned catalogs and save the vectors to data/embeddings/."""

    model_keys = list(MODELS) if model == 'all' else [model]     ## 'all' builds every model
    for key in model_keys:                                       ## check the names before doing any work
        get_model(key)

    for file_name in file_names:                                 ## one catalog at a time

        # Read the cleaned file saved by preprocessing.py
        path = clean_path(file_name)                             ## e.g. data/processed/fordham_course.xlsx_clean.parquet

        if not os.path.exists(path):                             ## stop if preprocessing has not been run
            raise FileNotFoundError(f'No cleaned file for {file_name}. Run first: uv run scripts/preprocessing.py {file_name}')

        courses = pd.read_parquet(path)                          ## load the cleaned courses
        typer.echo(f'Loaded {len(courses)} cleaned courses from {path}')   ## confirm what was loaded

        for key in model_keys:                                   ## one model at a time
            typer.echo(f'\nModel: {key} ({get_model(key)["name"]})')   ## which model is running
            vectors = embed_texts(courses['embedding_text'].tolist(), key)   ## embed every course's text
            save_index(file_name, key, vectors, courses)         ## save the vectors, metadata and info

            typer.echo(f'{file_name}: saved {vectors.shape[0]} {key} vectors of size {vectors.shape[1]} to {embeddings_dir}')   ## summary


@app.command()                                                   ## registers the search command
def search(query: str = typer.Argument(..., help = 'What the learner wants to study.'),        ## the search text
           file_name: str = typer.Option('fordham_course.xlsx', help = 'Catalog to search.'),  ## which catalog's embeddings
           model: str = typer.Option(DEFAULT_MODEL, help = 'gemini, gemma or minilm.'),         ## which model's embeddings
           k: int = typer.Option(5, help = 'Number of results.'),                             ## how many results to show
           difficulty: str = typer.Option(None, help = 'BEGINNER, INTERMEDIATE or ADVANCED.'),  ## optional level filter
           max_hours: float = typer.Option(None, help = 'Maximum average learning hours.')):   ## optional hours filter
    """Search saved embeddings for the courses closest to a query."""

    vectors, meta = load_index(file_name, model)                 ## load saved vectors and course info for this model
    results = search_courses(query, vectors, meta, model, k, difficulty, max_hours)   ## rank and filter

    columns = ['course_name', 'difficulty_level', 'avg_total_learning_hours', 'course_rating', 'score']   ## columns to print

    with pd.option_context('display.max_colwidth', 60, 'display.width', 200):   ## wider table so names are not cut short
        typer.echo(results[columns].to_string(index = False))    ## print the results table


@app.command('compare-models')                                   ## registers the compare-models command
def compare_models(query: str = typer.Argument(..., help = 'What the learner wants to study.'),        ## the search text
                   file_name: str = typer.Option('fordham_course.xlsx', help = 'Catalog to search.'),  ## which catalog
                   k: int = typer.Option(5, help = 'Number of results per model.')):                   ## how many results each
    """Run one query with every built model and show the results side by side."""

    tops = {}                                                    ## model -> its top-k course names
    for key in MODELS:                                           ## each model
        try:
            vectors, meta = load_index(file_name, key)           ## its saved embeddings
        except FileNotFoundError:                                ## not built yet: skip it
            typer.echo(f'(skipping {key}: not built)', err = True)
            continue
        results = search_courses(query, vectors, meta, key, k)   ## its top k
        tops[key] = list(results['course_name'])                 ## keep the names...
        typer.echo(f'\n{key}  (scores {results["score"].min():.2f}-{results["score"].max():.2f})')   ## ...and show the score range
        for i, name in enumerate(results['course_name'], start = 1):   ## numbered list
            typer.echo(f'  {i}. {name}')

    if len(tops) > 1:                                            ## overlap only makes sense with 2+ models
        typer.echo('\nShared results (same course in both top lists):')   ## how much the models agree
        keys = list(tops)                                        ## model names in order
        for i in range(len(keys)):                               ## every pair of models
            for j in range(i + 1, len(keys)):
                shared = len(set(tops[keys[i]]) & set(tops[keys[j]]))   ## courses in both lists
                typer.echo(f'  {keys[i]} & {keys[j]}: {shared}/{k}')


if __name__ == '__main__':                                       ## only when run as a script, not when imported
    app()                                                        ## start the CLI
