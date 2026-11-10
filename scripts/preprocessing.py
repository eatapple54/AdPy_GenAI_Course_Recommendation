# This script is responsible for preprocessing Coursera course catalog data.

import pandas as pd                              ## course tables (DataFrames), Excel/CSV/parquet files
import typer                                     ## command-line app and printing
import os                                        ## file paths and folders
import re                                        ## regular expressions for text cleaning
import hashlib                                   ## hashing, to generate IDs for courses without one
import html                                      ## decoding HTML entities like &amp;
import unicodedata                               ## normalizing Unicode text

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   ## project root: the folder above scripts/

data_dir = os.path.join(project_dir, 'data')                 ## where the raw catalog files live

processed_dir = os.path.join(data_dir, 'processed')          ## where the cleaned files are saved


# Keep the source extension so catalogs with the same stem do not overwrite each other.
# Parquet keeps list columns (skills, languages) as lists; CSV would turn them into text.
def clean_path(file_name: str) -> str:

    catalog_name = os.path.basename(file_name)

    return os.path.join(processed_dir, f'{catalog_name}_clean.parquet')


# Import specified csv files or excel files from the data directory and return a dictionary of DataFrames
def data_import(file_names: list[str] = typer.Argument(..., help = 'The list of csv file names or excel file names to import from the data directory.')) -> dict[str, pd.DataFrame]:

    data_dic = {}                                            ## file name -> its DataFrame

    for file_name in file_names:                             ## one file at a time

        file_path = os.path.join(data_dir, file_name)        ## full path inside data/
        extension = os.path.splitext(file_name)[1].lower()   ## e.g. '.xlsx', used to pick the reader

        if os.path.exists(file_path):                        ## only read files that exist

            if extension == '.csv':                          ## CSV file
                df = pd.read_csv(file_path)                  ## read it

            elif extension in ['.xlsx', '.xls']:             ## Excel file
                df = pd.read_excel(file_path)                ## read it

            else:                                            ## any other format is not supported
                typer.echo(f'Unsupported file format for {file_name}. Please change the file format to .csv or .xlsx/.xls.', err = True)   ## warn
                continue                                     ## skip this file

            data_dic[file_name] = df                         ## keep the loaded table

            typer.echo(f'Imported {file_name} successfully.')   ## confirm

        else:                                                ## file not found

            typer.echo(f'File {file_name} does not exist in the data directory.', err = True)   ## warn

    return data_dic                                          ## all tables that loaded

# Clean textual data and keep missing values
# This part is with thte help of codex
def clean_text(value):

    if pd.isna(value):                                       ## missing values stay missing
        return pd.NA

    # Convert to text and decode HTML entities
    text = html.unescape(str(value))                         ## e.g. '&amp;' -> '&'

    # Decode excel escape sequences like _x000D_ and _x000A_ to their corresponding characters
    text = re.sub(r"_x([0-9a-fA-F]{4})_", lambda m: chr(int(m[1], 16)), text)   ## e.g. '_x000A_' -> newline

    # Repair common UTF-8 mis-encodings, including Windows-1252 bytes that were mis-decoded as ISO-8859-1 or CP1252.

    def repair_token(match):                                 ## fixes one word at a time

        token = match[0]                                     ## the matched word

        for _ in range(2):                                   ## up to 2 passes, for text that was garbled twice

            if not any(marker in token for marker in ("Ã", "Â", "â€", "ï»¿")):   ## no signs of garbling...
                break                                        ## ...so leave the word alone

            try:

                encoded = b"".join(                          ## turn the garbled characters back into the original bytes
                    bytes([ord(char)]) if 0x80 <= ord(char) <= 0x9F   ## control-range characters map straight to bytes
                    else char.encode("cp1252")               ## everything else via the Windows-1252 table
                    for char in token
                )

                repaired = encoded.decode("utf-8")           ## read those bytes correctly, as UTF-8

            except (UnicodeEncodeError, UnicodeDecodeError):   ## not actually garbled the way we thought...
                break                                        ## ...so keep what we have

            token = repaired                                 ## use the repaired word

        return token                                         ## fixed (or unchanged) word

    text = re.sub(r"\S+", repair_token, text)                ## repair every word in the text
    text = unicodedata.normalize("NFC", text)                ## standard form for accented characters
    text = " ".join(text.replace("﻿", "").split())      ## remove stray BOM marks and collapse extra whitespace

    return pd.NA if text in {"", "-"} else text              ## empty or '-' counts as missing

# Combine skills learned and scorable skills into a single list, removing duplicates and ignoring case.
# Combine language columns into lists, removing duplicates and ignoring case.
def split_values(*values) -> list[str]:

    result = set()                                           ## a set drops duplicates automatically

    for value in values:                                     ## each column value passed in
        if pd.isna(value):                                   ## skip missing values
            continue

        for item in str(value).split(','):                   ## split comma-separated text

            item = item.strip()                              ## remove spaces around each item
            if item:                                         ## ignore empty items
                result.add(item.casefold())                  ## add in lowercase, so 'Python' and 'python' count once

    # Sorted so the order is the same on every run (set order changes between runs),
    # which keeps the embedding text, and so the embeddings, reproducible.
    return sorted(result)                                    ## alphabetical list


# Preprocess the course catalog data and return cleaned copies of DataFrames.
def preprocess_data(data_dic: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:

    processed_data_dic = {}                                  ## file name -> cleaned DataFrame

    text_columns = ['course_description', 'skills_learned', 'scorable_skills', 'domain', 'sub_domain', 'course_id', 'course_url',   ## columns the rest of the code expects
                    'course_language', 'subtitle_language', 'ml_translation', 'difficulty_level', 'university_industry_partner_name']

    for file_name, df in data_dic.items():                   ## one catalog at a time

        cleaned = df.copy()                                  ## work on a copy so the original is untouched

        cleaned.columns = [re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip('_') for col in cleaned.columns]   ## 'Course Name' -> 'course_name'

        if 'course_name' not in cleaned.columns:             ## course name is required
            raise ValueError(f'{file_name}: missing required \'Course Name\' column.')

        for column in cleaned.select_dtypes(include = ['object', 'string']).columns:   ## every text column

            cleaned[column] = cleaned[column].map(clean_text)   ## clean each value

        for column in text_columns:                          ## make sure every expected column exists
            if column not in cleaned.columns:
                cleaned[column] = pd.NA                      ## add it as empty if missing

        # Drop rows with missing course names and remove duplicates, resetting the index.
        cleaned = cleaned.dropna(subset = ['course_name']).drop_duplicates().reset_index(drop = True)   ## remove untitled and duplicate rows

        # Check numerical features and set invalid values to NaN
        numeric_features = {'avg_total_learning_hours': (0, None),        ## column: (minimum, maximum); None = no maximum
                            'learning_hours_by_instructor': (0, None),
                            'course_rating': (0, 5),                      ## ratings must be 0-5
                            'enrollment_count': (0, None)}

        for column, (minimum, maximum) in numeric_features.items():   ## check each numeric column

            if column not in cleaned.columns:                ## add the column as empty if missing
                cleaned[column] = pd.NA

            values = pd.to_numeric(cleaned[column], errors = 'coerce')   ## invalid text becomes NaN
            valid = (values >= minimum) & (values < float('inf'))   ## at least the minimum and not infinite

            if maximum is not None:                          ## if there is a maximum...
                valid = valid & (values <= maximum)          ## ...also check it

            if 'hours' in column:                            ## hours must be above zero
                valid = valid & (values > 0)

            cleaned[column] = values.where(valid)            ## invalid values become NaN

        # Check difficulty level and set invalid values to NaN, converting to uppercase and replacing 'NOT CALIBRATED' with NaN.
        cleaned['difficulty_level'] = (cleaned['difficulty_level'].astype('string').str.upper().replace({'NOT CALIBRATED': pd.NA}))   ## e.g. 'Beginner' -> 'BEGINNER'

        # Generate a unique course ID based on the course_id, course_url, or a hash of other identifying fields.
        # Some course ids are missing.
        def course_id(row):

            if pd.notna(row['course_id']):                   ## keep the existing ID when there is one
                return str(row['course_id'])

            if pd.notna(row['course_url']):                  ## otherwise build it from the URL
                identity = str(row['course_url'])

            else:                                            ## no URL either: build it from name, partner and language
                identity = '|'.join(str(row[column]) if pd.notna(row[column]) else '' for column in ('course_name', 'university_industry_partner_name', 'course_language'))

            # This part is with the help of codex
            return 'generated_' + hashlib.sha256(identity.encode("utf-8")).hexdigest()   ## same input always gives the same ID

        cleaned['course_id'] = pd.Series([course_id(row) for _, row in cleaned.iterrows()], index = cleaned.index, dtype = 'string')   ## fill in an ID for every row

        # Raise an error if there are conflicting rows sharing the same Course ID.
        if cleaned['course_id'].duplicated().any():          ## IDs must be unique
            raise ValueError(f'{file_name}: conflicting rows share a Course ID.')

        cleaned['skills'] = [split_values(learned, scorable) for learned, scorable in zip(cleaned['skills_learned'], cleaned['scorable_skills'])]   ## one combined skills list per course

        for source, target in (                              ## turn each language column into a list column
            ('course_language', 'course_languages'),
            ('subtitle_language', 'subtitle_languages'),
            ('ml_translation', 'translated_languages'),
        ):
            cleaned[target] = cleaned[source].map(split_values)   ## e.g. 'English, Spanish' -> ['english', 'spanish']

        def embedding_text(row):                             ## builds the text that gets embedded for one course

            parts = [f"Course: {row['course_name']}"]        ## always start with the name

            for label, column in (('Domain', 'domain'), ('Sub-domain', 'sub_domain')):   ## add domain and sub-domain

                if pd.notna(row[column]):                    ## only if present
                    parts.append(f'{label}: {row[column]}')

            if row['skills']:                                ## add skills if there are any

                parts.append("Skills: " + ", ".join(row['skills']))

            if pd.notna(row['course_description']):          ## add the description if present
                parts.append("Description: " + row['course_description' ])

            return '\n\n'.join(parts)                        ## sections separated by blank lines

        cleaned['embedding_text'] = pd.Series([embedding_text(row) for _, row in cleaned.iterrows()], index = cleaned.index)   ## embedding text for every course

        processed_data_dic[file_name] = cleaned              ## keep the cleaned table

        typer.echo(                                          ## report how many rows were kept and removed
            f'Preprocessed {file_name}: {len(cleaned)} courses retained; '
            f'{len(df) - len(cleaned)} untitled or duplicate rows removed.'
        )

    return processed_data_dic                                ## all cleaned tables

# Main execution function for the CLI, which imports and preprocesses the specified data files.
def main(file_names: list[str] = typer.Argument(..., help = 'Names of CSV or Excel files inside the data folder.')):

    imported = data_import(file_names)                       ## load the raw files

    processed = preprocess_data(imported)                    ## clean them

    os.makedirs(processed_dir, exist_ok = True)              ## create data/processed/ if needed

    for file_name, df in processed.items():                  ## save each cleaned table

        df.to_parquet(clean_path(file_name), index = False)  ## write the cleaned parquet file
        typer.echo(f'{file_name}: {len(df)} courses saved to {clean_path(file_name)}')   ## confirm where it went


if __name__ == "__main__":                                   ## only when run as a script, not when imported
    typer.run(main)                                          ## start the CLI
