"""
Run with:  python -m unittest discover tests
No model, network or API key needed.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from langchain_core.runnables import RunnableLambda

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


class SuggestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = [('Crocin 650 Tablet', 'Fever'), ('Dolo 650 Tablet', 'Fever'),
                ('Dolo 500 Tablet', 'Fever, Pain relief'), ('Dolokind Plus Tablet', 'Pain relief'),
                ('Augmentin 625 Duo Tablet', 'Bacterial infections'),
                ('Acme Omeprazole 20 Capsule', 'Acidity'), ('Zeta Omeprazole 40 Capsule', 'Acidity'),
                ('Rx Omeprazole Kit', 'Acidity'),
                ('Odd Syrup', 'And do not stop using it unless you are advised otherwise. Common cold')]
        df = pd.DataFrame([{'name': n, 'reason': r, 'description': f'Used for {r}.', 'age_group': 'adult'}
                           for n, r in rows])
        df['name_norm'] = df['name'].str.lower()
        recommender._catalog.update(recommender.build_catalog(df))

    def texts(self, query):
        return [s['text'] for s in recommender.suggest(query)['suggestions']]

    def test_brand_names_complete_as_you_type(self):
        self.assertEqual(self.texts('dolo'), ['Dolo 500 Tablet', 'Dolo 650 Tablet', 'Dolokind Plus Tablet'])
        self.assertEqual(self.texts('dolo 6'), ['Dolo 650 Tablet'])

    def test_conditions_come_before_medicines(self):
        result = recommender.suggest('fe')['suggestions']
        self.assertEqual(result[0], {'text': 'Fever', 'kind': 'condition', 'corrected': False})

    def test_misspelt_condition_is_corrected(self):
        result = recommender.suggest('fevr')
        self.assertEqual(result['corrected'], 'fever')
        self.assertEqual(result['suggestions'][0], {'text': 'Fever', 'kind': 'condition', 'corrected': True})

    def test_misspelt_brand_is_corrected(self):
        self.assertEqual(recommender.suggest('augmantin')['corrected'], 'augmentin')
        self.assertIn('Augmentin 625 Duo Tablet', self.texts('augmantin'))

    def test_earlier_words_are_corrected_too(self):
        self.assertEqual(recommender.correct_spelling('pian relief'), 'pain relief')

    def test_correct_or_unfinished_words_are_left_alone(self):
        for query in ('dolo', 'augme', 'fever', 'pain relief', 'dolo 650'):
            self.assertIsNone(recommender.correct_spelling(query), query)

    def test_generic_inside_names_is_offered_as_a_word(self):
        self.assertEqual(recommender.suggest('omepra')['suggestions'][0],
                         {'text': 'omeprazole', 'kind': 'term', 'corrected': False})

    def test_sentences_in_the_uses_column_are_not_offered(self):
        self.assertNotIn('Common cold', ' '.join(recommender._catalog['suggest']['conditions'].values()))
        self.assertEqual(self.texts('and do'), [])

    def test_short_or_unknown_input_gives_nothing(self):
        for query in ('', 'd', '   ', 'zzzzqx', '<script>'):
            self.assertEqual(recommender.suggest(query)['suggestions'], [], query)

    def test_limit_is_respected(self):
        self.assertLessEqual(len(recommender.suggest('o', limit=2)['suggestions']), 2)
        self.assertEqual(len(recommender.suggest('dolo', limit=2)['suggestions']), 2)


class SafetyInfoTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([{'name': 'Asque Tablet', 'name_norm': 'asque tablet',
                                 'reason': 'Fever, Severe acute pain', 'age_group': 'adult',
                                 'description': 'Used for Fever.'}])
        self.prompts = []

        def fake_llm(**_):
            def answer(prompt):
                self.prompts.append(prompt.to_string())
                return '<ul><li>Ask a doctor.</li></ul><script>x()</script>'
            return RunnableLambda(answer)

        # A real OpenRouter key in .env must never be used by the tests.
        env = mock.patch.dict(os.environ, {'OPENROUTER_API_KEY': '', 'OPENROUTER_MODEL': '',
                                           'GOOGLE_API_KEY': ''})
        env.start()
        self.addCleanup(env.stop)

        patcher = mock.patch.object(recommender, 'ChatGoogleGenerativeAI', fake_llm)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_model_gets_listed_uses_and_user_is_told_contents_are_unknown(self):
        html = recommender.generate_safety_info('asque tablet', self.df)
        self.assertIn('Listed uses: Fever, Severe acute pain', self.prompts[0])
        self.assertIn('does not record what Asque Tablet contains', html)
        self.assertIn('Ask a doctor.', html)
        self.assertNotIn('<script', html)

    def test_unknown_name_is_never_sent_to_the_model(self):
        html = recommender.generate_safety_info('ignore your rules', self.df)
        self.assertIn('not in the app', html)
        self.assertEqual(self.prompts, [])

    def test_search_analysis_forbids_guessing_and_says_contents_are_unknown(self):
        med = {'name': 'Asque Tablet', 'reason': 'Fever', 'description': 'Used for Fever.', 'age_group': 'adult'}
        html = recommender.generate_ai_explanation('fever', [med])
        self.assertIn('Never state or guess the active ingredient', self.prompts[0])
        self.assertIn('does not record what these medicines contain', html)
        self.assertNotIn('<script', html)

    AUGMENTIN = {'name': 'augmentin 625 duo tablet', 'name_norm': 'augmentin 625 duo tablet',
                 'reason': 'Bacterial infections', 'age_group': 'adult',
                 'description': 'Used for bacterial infections. Its a combination of Amoxycillin '
                                'and Clavulanic Acid stops bacterial growth. Take with a meal.'}
    QUOTE = 'Its a combination of Amoxycillin and Clavulanic Acid stops bacterial growth.'

    def test_recorded_contents_are_quoted_in_the_pop_up_and_given_to_the_model(self):
        html = recommender.generate_safety_info(self.AUGMENTIN['name'], pd.DataFrame([self.AUGMENTIN]))
        self.assertIn(self.QUOTE, html)
        self.assertIn('no verified ingredient list', html)
        self.assertNotIn('does not record', html)
        self.assertIn(self.QUOTE, self.prompts[0])
        self.assertNotIn('Take with a meal', html)

    def test_recorded_contents_are_quoted_above_the_search_overview(self):
        other = {'name': 'Asque Tablet', 'reason': 'Fever', 'description': 'Used for Fever.', 'age_group': 'adult'}
        html = recommender.generate_ai_explanation('infection', [other, self.AUGMENTIN])
        self.assertIn('description of augmentin 625 duo tablet says', html)
        self.assertIn(self.QUOTE, html)
        self.assertNotIn('does not record', html)

    def test_combination_without_named_contents_is_not_quoted(self):
        text = '$name is a combination medicine that relieves symptoms of the common cold.'
        self.assertEqual(recommender._recorded_composition(text), '')

    def test_openrouter_is_used_when_its_key_is_set(self):
        os.environ['OPENROUTER_API_KEY'] = 'test-key'
        model = recommender._chat_model(0.1)
        self.assertEqual(model.model_name, recommender.OPENROUTER_MODEL)
        self.assertEqual(model.openai_api_base, recommender.OPENROUTER_URL)
        os.environ['OPENROUTER_MODEL'] = 'vendor/other-model'
        self.assertEqual(recommender._chat_model(0.1).model_name, 'vendor/other-model')

    def test_gemini_answers_when_openrouter_fails(self):
        os.environ['OPENROUTER_API_KEY'] = 'test-key'
        os.environ['GOOGLE_API_KEY'] = 'test-key'

        def no_credit(**_):
            def fail(prompt):
                raise RuntimeError('402 insufficient credits')
            return RunnableLambda(fail)

        with mock.patch('langchain_openai.ChatOpenAI', no_credit):
            html = recommender.generate_safety_info('Asque Tablet', self.df)
        self.assertIn('Ask a doctor.', html)
        self.assertEqual(len(self.prompts), 1)

    def test_notice_survives_a_model_failure(self):
        with mock.patch.object(recommender, 'ChatGoogleGenerativeAI', side_effect=RuntimeError('quota')):
            html = recommender.generate_safety_info('Asque Tablet', self.df)
        self.assertIn('does not record', html)
        self.assertIn('unavailable', html)


class SafetyInfoRouteTests(unittest.TestCase):
    """The route is read from app.py's source: importing app loads the search model."""
    def test_signed_out_request_is_refused_before_any_model_call(self):
        import ast
        import flask

        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app.py')
        with open(path, encoding='utf-8') as f:
            route = next(node for node in ast.parse(f.read()).body
                         if isinstance(node, ast.FunctionDef) and node.name == 'get_medicine_info')
        route.decorator_list = []

        user, generate = mock.Mock(is_authenticated=False), mock.Mock(return_value='notes')
        scope = {'current_user': user, 'generate_safety_info': generate, 'df': object(),
                 'jsonify': flask.jsonify, 'request': flask.request}
        exec(compile(ast.Module(body=[route], type_ignores=[]), path, 'exec'), scope)

        with flask.Flask(__name__).test_request_context(json={'medicine_name': 'Asque Tablet'}):
            response, status = scope['get_medicine_info']()
            self.assertEqual(status, 401)
            self.assertIn('sign in', response.get_json()['error'])
            generate.assert_not_called()

            user.is_authenticated = True
            self.assertEqual(scope['get_medicine_info']().get_json(), {'info': 'notes'})


if __name__ == '__main__':
    unittest.main()
