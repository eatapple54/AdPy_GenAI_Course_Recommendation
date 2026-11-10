import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import emb, preprocessing


class PreprocessingTests(unittest.TestCase):
    def test_invalid_numbers_become_missing(self):
        raw = pd.DataFrame({
            'Course Name': ['Python', 'SQL', 'Statistics'],
            'Course Rating': ['not rated', '4.5', '6'],
            'Avg Total Learning Hours': ['unknown', '2', '0'],
        })
        result = preprocessing.preprocess_data({'catalog.csv': raw})['catalog.csv']
        self.assertTrue(pd.isna(result.loc[0, 'course_rating']))
        self.assertEqual(result.loc[1, 'course_rating'], 4.5)
        self.assertTrue(pd.isna(result.loc[2, 'course_rating']))
        self.assertTrue(pd.isna(result.loc[0, 'avg_total_learning_hours']))
        self.assertEqual(result.loc[1, 'avg_total_learning_hours'], 2)
        self.assertTrue(pd.isna(result.loc[2, 'avg_total_learning_hours']))

    def test_same_stem_catalogs_export_separately_and_keep_lists(self):
        raw = pd.DataFrame({'Course Name': ['Python'], 'Skills Learned': ['Python, SQL']})
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(preprocessing, 'processed_dir', directory):
                with patch.object(preprocessing, 'data_import', return_value={
                    'catalog.csv': raw,
                    'catalog.xlsx': raw.assign(**{'Course Name': ['Excel']}),
                }):
                    preprocessing.main(['catalog.csv', 'catalog.xlsx'])
                csv = pd.read_parquet(preprocessing.clean_path('catalog.csv'))
                excel = pd.read_parquet(preprocessing.clean_path('catalog.xlsx'))
                self.assertEqual(csv.loc[0, 'course_name'], 'Python')
                self.assertEqual(excel.loc[0, 'course_name'], 'Excel')
                self.assertEqual(list(csv.loc[0, 'skills']), ['python', 'sql'])


class EmbeddingTests(unittest.TestCase):
    def test_empty_input_does_not_call_any_provider(self):
        with patch.object(emb, 'embed_gemini') as gemini, patch.object(emb, 'embed_local') as local:
            for model in emb.MODELS:
                with self.subTest(model=model), self.assertRaisesRegex(ValueError, 'empty'):
                    emb.embed_texts([], model)
            gemini.assert_not_called()
            local.assert_not_called()

    def test_build_empty_catalog_does_not_save_index(self):
        with patch.object(emb.os.path, 'exists', return_value=True):
            with patch.object(emb.pd, 'read_parquet', return_value=pd.DataFrame({'embedding_text': []})):
                with patch.object(emb, 'save_index') as save:
                    with self.assertRaisesRegex(ValueError, 'empty'):
                        emb.build(['empty.csv'], model='minilm')
                    save.assert_not_called()

    def test_catalog_indexes_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(emb, 'embeddings_dir', directory):
                for name, vector in [('catalog.csv', [1., 0.]), ('catalog.xlsx', [0., 1.])]:
                    courses = pd.DataFrame({column: [None] for column in emb.META_COLUMNS})
                    courses['course_name'] = [name]
                    emb.save_index(name, 'minilm', np.array([vector]), courses)
                for name, vector in [('catalog.csv', [1., 0.]), ('catalog.xlsx', [0., 1.])]:
                    vectors, metadata = emb.load_index(name, 'minilm')
                    np.testing.assert_array_equal(vectors, [vector])
                    self.assertEqual(metadata.loc[0, 'course_name'], name)
                self.assertEqual(len(list(Path(directory).iterdir())), 6)

    def test_hour_limits_filter_and_preserve_ranking(self):
        vectors = np.array([[1., 0.], [0.6, 0.8], [0., 1.]])
        metadata = pd.DataFrame({
            'course_name': ['Long', 'Short', 'Unknown'],
            'avg_total_learning_hours': [20., 2., float('nan')],
        })
        with patch.object(emb, 'embed_texts', return_value=np.array([[1., 0.]])):
            self.assertTrue(emb.search_courses('test', vectors, metadata, max_hours=0).empty)
            limited = emb.search_courses('test', vectors, metadata, max_hours=2)
            self.assertEqual(limited['course_name'].tolist(), ['Short'])
            unlimited = emb.search_courses('test', vectors, metadata)
            self.assertEqual(unlimited['course_name'].tolist(), ['Long', 'Short', 'Unknown'])

    def test_invalid_hour_limits_rejected_before_embedding(self):
        with patch.object(emb, 'embed_texts') as embed:
            for limit in [-1., float('inf'), float('nan')]:
                with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'max_hours'):
                    emb.search_courses('test', np.empty((0, 2)), pd.DataFrame(), max_hours=limit)
            embed.assert_not_called()


if __name__ == '__main__':
    unittest.main()
