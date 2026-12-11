"""
Run with:  python -m unittest discover tests
No model, network or API key needed.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

import recommender
from user_store import UserStore


class FakeRemote:
    def __init__(self, data=None, private=True, fail_download=False):
        self.data, self.private, self.fail_download = data, private, fail_download
        self.uploads = []

    def is_private(self):
        return self.private

    def download(self):
        if self.fail_download:
            raise OSError("network down")
        return json.loads(json.dumps(self.data)) if self.data is not None else None

    def upload(self, payload):
        self.uploads.append(json.loads(payload))
        self.data = self.uploads[-1]


def names(records):
    return sorted(r['username'] for r in records.values())


ALICE = {'id-a': {'username': 'alice', 'password': 'scrypt:x', 'search_history': []}}


class UserStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, 'users.json')

    def test_failed_pull_never_overwrites_remote(self):
        remote = FakeRemote(data=ALICE, fail_download=True)
        store = UserStore(self.path, remote)
        store.create('bob', 'password123')
        self.assertFalse(store.sync_once())
        self.assertEqual(remote.uploads, [])
        # Once the download works again, both accounts survive.
        remote.fail_download = False
        self.assertTrue(store.sync_once())
        self.assertEqual(names(remote.data), ['alice', 'bob'])

    def test_public_dataset_is_never_written(self):
        remote = FakeRemote(data=ALICE, private=False)
        store = UserStore(self.path, remote)
        store.create('bob', 'password123')
        store.sync_once()
        self.assertEqual(remote.uploads, [])

    def test_local_password_change_beats_older_remote_copy(self):
        with open(self.path, 'w') as f:
            json.dump(ALICE, f)
        store = UserStore(self.path, FakeRemote(data=ALICE))
        store.set_password('id-a', 'new-password')
        store.sync_once()
        self.assertNotEqual(store.remote.data['id-a']['password'], 'scrypt:x')

    def test_corrupt_file_raises_instead_of_erasing_accounts(self):
        with open(self.path, 'w') as f:
            f.write('{not json')
        with self.assertRaises(ValueError):
            UserStore(self.path).create('bob', 'password123')
        with open(self.path) as f:
            self.assertEqual(f.read(), '{not json')


class SanitizeTests(unittest.TestCase):
    def test_active_content_is_removed(self):
        dirty = ('```html\n<p onclick="x()">ok <strong>bold</strong></p>'
                 '<img src=x onerror=alert(1)><script>alert(2)</script>'
                 '<a href="javascript:alert(3)">link</a>\n```')
        clean = recommender.sanitize_html(dirty)
        for bad in ('onclick', 'onerror', '<img', '<script', 'alert(2)', 'javascript:', '```'):
            self.assertNotIn(bad, clean)
        self.assertIn('<strong>bold</strong>', clean)

    def test_disclaimer_class_is_kept(self):
        html = '<div class="medical-disclaimer">Consult a doctor.</div>'
        self.assertEqual(recommender.sanitize_html(html), html)


class NoHits:
    """Vector store where nothing is similar enough."""
    def similarity_search_with_score(self, query, k):
        return []


class NameSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = [('Crocin 650 Tablet', 'Fever'), ('Dolo 650 Tablet', 'Fever'),
                ('Augmentin 625 Duo Tablet', 'Bacterial infections')]
        df = pd.DataFrame([{'name': n, 'reason': r, 'description': f'Used for {r}.', 'age_group': 'adult'}
                           for n, r in rows])
        df['name_norm'] = df['name'].str.lower()
        recommender._catalog.update(recommender.build_catalog(df))
        cls.df = df

    def search(self, query):
        return recommender.search_medicines(query, self.df, NoHits())

    def test_brand_name(self):
        self.assertEqual(self.search('crocin')['name'].tolist(), ['Crocin 650 Tablet'])

    def test_misspelled_brand(self):
        self.assertEqual(self.search('augmantin').iloc[0]['Match_Label'], 'Similar name')

    def test_symptom_sentence_is_not_corrected_into_a_brand(self):
        self.assertTrue(self.search('augmantin while sleeping').empty)

    def test_nonsense_returns_nothing(self):
        for query in ('asdfgh', 'tablet', 'zz'):
            self.assertTrue(self.search(query).empty, query)


if __name__ == '__main__':
    unittest.main()
