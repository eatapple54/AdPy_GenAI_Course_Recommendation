"""Adapter from saved embedding search results to local course evidence."""

import numpy as np
import pandas as pd

from .section_retrieval import CatalogCandidate


class CatalogSearch:
    def __init__(self, vectors, metadata, *, search_courses, model_key):
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[1] == 0 or len(vectors) != len(metadata):
            raise ValueError('Embedding vectors and metadata have incompatible shapes. Rebuild the index.')
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError('Embedding index contains invalid vectors. Rebuild the index.')
        required = {'course_id', 'course_name', 'embedding_text'}
        if not required.issubset(metadata.columns):
            raise ValueError('Embedding metadata is missing required course evidence. Rebuild the index.')
        if metadata['course_id'].isna().any() or metadata['course_id'].astype(str).duplicated().any():
            raise ValueError('Embedding metadata must contain distinct, non-missing course IDs.')
        self.vectors = vectors
        self.metadata = metadata
        self.search_courses = search_courses
        self.model_key = model_key

    def __call__(self, query, top_k):
        if self.metadata.empty:
            return ()
        # Difficulty is assessed after retrieval. Weekly time is not an hours filter.
        rows = self.search_courses(query, self.vectors, self.metadata, self.model_key, k=top_k)
        known = self.metadata.set_index(self.metadata['course_id'].astype(str))
        candidates = []
        for _, row in rows.iterrows():
            course_id = str(row['course_id'])
            if course_id not in known.index:
                raise ValueError('Search returned a course outside the local index.')
            # Display information always comes from the local index, never AI output.
            source = known.loc[course_id]
            def text(column):
                value = source.get(column)
                return None if value is None or pd.isna(value) else str(value)
            hours = pd.to_numeric(source.get('avg_total_learning_hours'), errors='coerce')
            hours = float(hours) if pd.notna(hours) and np.isfinite(hours) and hours > 0 else None
            candidates.append(CatalogCandidate(
                course_id=course_id, course_name=text('course_name'),
                evidence_text=text('embedding_text'), similarity=float(row['score']),
                difficulty=text('difficulty_level'), hours=hours,
                course_url=text('course_url'), provider=text('university_industry_partner_name'),
            ))
        return tuple(candidates)
