"""
Medicine search.

The dataset has ~248k brand rows but only ~1.1k distinct (reason, description)
"profiles". The vector index holds one entry per profile, so it covers every
medicine and still builds in seconds. Brand-name queries are matched on the name.
"""
import bisect
import difflib
import hashlib
import heapq
import itertools
import os
import re
from collections import Counter
from html import escape

import nh3
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

DATA_FILE = "Datasets/final_medicine_dataset_with_age_group.csv"
INDEX_DIR = "chroma_db"
COLLECTION = "medicine_profiles"
SUB_COLS = ['substitute0', 'substitute1', 'substitute2', 'substitute3', 'substitute4']

# Absolute cosine-similarity cut-offs for all-MiniLM-L6-v2. Below MIN nothing is shown.
MIN_SIMILARITY = 0.50
STRONG_SIMILARITY = 0.65

# Used when OPENROUTER_API_KEY is set; OPENROUTER_MODEL picks a different model.
OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "anthropic/claude-sonnet-5.5"

# Filler found in almost every description; it carries no meaning for search.
_BOILERPLATE = ("It affects various body parts.", "Consult a doctor for usage instructions.")
# Words that appear in thousands of product names and must not count as a name search.
_FORM_WORDS = {
    'tablet', 'tablets', 'syrup', 'capsule', 'capsules', 'injection', 'cream', 'gel', 'drop',
    'drops', 'ointment', 'suspension', 'solution', 'lotion', 'powder', 'spray', 'medicine',
}

_ALLOWED_TAGS = {"p", "ul", "ol", "li", "strong", "em", "b", "i", "br", "h3", "h4", "div"}


def sanitize_html(raw):
    """LLM output is untrusted: keep basic formatting tags, drop everything else."""
    text = re.sub(r"^\s*```(?:html)?|```\s*$", "", raw or "")
    return nh3.clean(text, tags=_ALLOWED_TAGS, attributes={"div": {"class"}})


def _chat_model(temperature):
    """
    The OpenRouter model when its key is set, otherwise Gemini. If OpenRouter fails
    (no credit, outage) and a Gemini key exists, Gemini answers instead.
    """
    def gemini():
        return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=temperature)

    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return gemini()
    from langchain_openai import ChatOpenAI
    # No temperature: several of the stronger models do not accept it.
    model = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL") or OPENROUTER_MODEL,
        api_key=key, base_url=OPENROUTER_URL,
        max_tokens=1500, timeout=45, max_retries=1,
        # Short answers on a page the user is waiting for: keep reasoning light.
        extra_body={"reasoning": {"effort": "low"}},
    )
    if not os.getenv("GOOGLE_API_KEY"):
        return model

    def report(run):
        # A silent fallback would hide an empty OpenRouter balance.
        reason = (run.error or "unknown error").splitlines()[0][:200]
        print(f"OpenRouter failed, using Gemini instead: {reason}")

    return model.with_listeners(on_error=report).with_fallbacks([gemini()])


def _normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_dataframe(path):
    df = pd.read_csv(path, dtype=str).fillna('')
    missing = {'name', 'reason', 'description', 'age_group', *SUB_COLS} - set(df.columns)
    if missing:
        # Typical cause: the file is still a Git LFS pointer.
        raise ValueError(f"{path} is missing columns {sorted(missing)}. Did you run 'git lfs pull'?")
    for col in ('name', 'reason', 'description'):
        df[col] = df[col].str.strip()
    df['name_norm'] = (df['name'].str.lower()
                       .str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
    return df


def build_catalog(df):
    """Derive the lookup tables used by search."""
    pairs = df[['reason', 'description']]
    texts = {}
    for reason, description in pairs.drop_duplicates().itertuples(index=False):
        detail = description
        for filler in _BOILERPLATE:
            detail = detail.replace(filler, '')
        texts[(reason, description)] = f"{reason}. {detail.strip()}"

    profiles = {}   # id -> {"text", "rows"}
    for key, rows in pairs.groupby(['reason', 'description'], sort=False).groups.items():
        text = texts[key]
        profile_id = hashlib.sha1(text.encode('utf-8')).hexdigest()
        profile = profiles.setdefault(profile_id, {"text": text, "rows": []})
        profile["rows"].extend(int(i) for i in rows)

    first_words = {}   # first letter -> brand words, for typo matching
    for word in df['name_norm'].str.split(' ', n=1).str[0].unique():
        if len(word) >= 4:
            first_words.setdefault(word[0], []).append(word)

    return {
        "profiles": profiles,
        "condition_words": set(_normalize(' '.join(df['reason'].unique())).split()),
        "first_words": first_words,
        "suggest": build_suggest_index(df),
    }


# Filled by load_model_components(). Kept out of df.attrs, which pandas deep-copies
# on almost every operation.
_catalog = {}


def load_model_components(data_path=DATA_FILE, index_dir=INDEX_DIR):
    """Load the data and the profile index, building the index if it is missing or stale."""
    print("--- Initializing Recommender (ChromaDB + LangChain + HuggingFace) ---")
    try:
        df = load_dataframe(data_path)
        _catalog.clear()
        _catalog.update(build_catalog(df))

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        def open_store():
            return Chroma(
                collection_name=COLLECTION,
                embedding_function=embeddings,
                persist_directory=index_dir,
                collection_metadata={"hnsw:space": "cosine"},
            )

        vector_store = open_store()
        profiles = _catalog["profiles"]
        if set(vector_store.get(include=[])["ids"]) != set(profiles):
            print(f"Building search index for {len(profiles)} medicine profiles...")
            vector_store.delete_collection()
            vector_store = open_store()
            ids = list(profiles)
            for start in range(0, len(ids), 500):
                batch = ids[start:start + 500]
                vector_store.add_texts(
                    texts=[profiles[i]["text"] for i in batch],
                    metadatas=[{"profile_id": i} for i in batch],
                    ids=batch,
                )

        covered = sum(len(p["rows"]) for p in profiles.values())
        if covered != len(df):
            raise RuntimeError(f"Index covers {covered} of {len(df)} medicines")
        print(f"Recommender ready: {len(df)} medicines, {len(profiles)} profiles.")
        return embeddings, vector_store, df

    except Exception as e:
        print(f"\nERROR loading components: {e}")
        return None, None, None


# ---------------------------------------------------------------
# Search
# ---------------------------------------------------------------
def _semantic_hits(query, vector_store, k=30):
    """[(profile_id, cosine similarity)] at or above MIN_SIMILARITY, best first."""
    hits = vector_store.similarity_search_with_score(query, k=k)
    scored = [(doc.metadata["profile_id"], 1.0 - distance) for doc, distance in hits]
    return [(pid, sim) for pid, sim in scored if sim >= MIN_SIMILARITY]


def _label(similarity):
    return "Strong match" if similarity >= STRONG_SIMILARITY else "Possible match"


def _result(df, rows, labels):
    matched = df.loc[rows].copy()
    matched['Match_Label'] = labels
    return matched


def _name_rows(df, query, limit, whole_prefix):
    """Rows whose name starts with the query (whole_prefix) or merely contains it."""
    names = df['name_norm']
    if whole_prefix:
        mask = (names == query) | names.str.startswith(query + ' ')
    else:
        mask = (' ' + names + ' ').str.contains(f' {query} ', regex=False)
        if not mask.any() and len(query) >= 5:
            mask = names.str.startswith(query)
    return df.index[mask].drop_duplicates()[:limit].tolist()


def _brand_rows(df, profiles, hits, limit):
    """One brand per matching profile first, then a second round, until `limit`."""
    rows, labels, seen = [], [], set()
    for depth in range(limit):
        for pid, similarity in hits:
            members = profiles[pid]["rows"]
            if depth < len(members) and len(rows) < limit:
                name = df.at[members[depth], 'name_norm']
                if name not in seen:
                    seen.add(name)
                    rows.append(members[depth])
                    labels.append(_label(similarity))
        if len(rows) >= limit:
            break
    return rows, labels


def search_medicines(query, df, vector_store, limit=10):
    """
    Return up to `limit` medicines with a Match_Label, or an empty DataFrame when
    nothing is a confident match.
    """
    q = _normalize(query)
    if len(q) < 3:
        return pd.DataFrame()

    words = set(q.split())
    could_be_name = not (words <= _catalog["condition_words"] or words <= _FORM_WORDS)

    if could_be_name:
        rows = _name_rows(df, q, limit, whole_prefix=True)
        if rows:
            return _result(df, rows, "Name match")

    hits = _semantic_hits(query, vector_store)
    strong = bool(hits) and hits[0][1] >= STRONG_SIMILARITY

    if could_be_name and not strong:
        rows = _name_rows(df, q, limit, whole_prefix=False)
        if rows:
            return _result(df, rows, "Name match")

    if hits:
        rows, labels = _brand_rows(df, _catalog["profiles"], hits, limit)
        return _result(df, rows, labels)

    # Misspelled brand name. Only for a lone word (plus strength or form), so that a
    # sentence describing a symptom is never "corrected" into a drug.
    word, *rest = q.split()
    if could_be_name and all(w.isdigit() or w in _FORM_WORDS for w in rest):
        close = difflib.get_close_matches(word, _catalog["first_words"].get(word[0], []), n=3, cutoff=0.85)
        close = [c for c in close if abs(len(c) - len(word)) <= 1]
        if close:
            rows = _name_rows(df, close[0], limit, whole_prefix=True)
            if rows:
                return _result(df, rows, "Similar name")

    return pd.DataFrame()


# ---------------------------------------------------------------
# Search-bar suggestions and spelling correction
# ---------------------------------------------------------------
SUGGEST_LIMIT = 8
_SPELL_CUTOFF = 0.8
# A partly typed word is only "corrected" when the fix is this many times more common
# than everything the typed letters could still turn into.
_SPELL_DOMINANCE = 20
_AFTER_ALL = '\x7f'   # sorts after every character _normalize keeps


def _prefix_slice(keys, prefix):
    """keys[lo:hi] are the entries of the sorted list `keys` that start with `prefix`."""
    return bisect.bisect_left(keys, prefix), bisect.bisect_left(keys, prefix + _AFTER_ALL)


def build_suggest_index(df):
    """Sorted names and conditions for prefix lookup, and word counts for spelling correction."""
    names = (df.loc[df['name_norm'] != '', ['name_norm', 'name']]
             .drop_duplicates('name_norm').sort_values('name_norm'))

    conditions, condition_rows = {}, Counter()   # normalized -> label, -> medicines listed for it
    for reason, rows in df['reason'].value_counts().items():
        for part in reason.split(','):
            label = ' '.join(part.split()).rstrip('.')
            key = _normalize(label)
            # A few rows hold description sentences ("$name is ...", "And do not ...") instead of uses.
            if key and '$' not in label and '. ' not in label:
                conditions.setdefault(key, label[:1].upper() + label[1:])
                condition_rows[key] += rows

    # How common each word is: product names containing it, medicines listed for a condition using it.
    words = Counter()
    for name in names['name_norm']:
        words.update({w for w in name.split() if len(w) >= 3 and w.isalpha()})
    for key, rows in condition_rows.items():
        for w in set(key.split()):
            if len(w) >= 3 and w.isalpha():
                words[w] += rows

    vocab = sorted(words)
    by_start = {}   # first letter, and first two letters -> words
    for w in vocab:
        by_start.setdefault(w[0], []).append(w)
        by_start.setdefault(w[:2], []).append(w)

    return {
        "name_keys": names['name_norm'].tolist(),
        "names": names['name'].tolist(),
        "conditions": conditions,
        "condition_rows": condition_rows,
        "word_count": words,
        "vocab": vocab,
        "vocab_totals": list(itertools.accumulate((words[w] for w in vocab), initial=0)),
        "by_start": by_start,
        "cache": {},
    }


def _match_conditions(index, q, limit):
    """Conditions that start with q, then those with a word starting with q; most listed first."""
    found = []
    for key, label in index["conditions"].items():
        if key.startswith(q):
            found.append((0, -index["condition_rows"][key], len(key), label))
        elif len(q) >= 3 and f" {q}" in f" {key}":
            found.append((1, -index["condition_rows"][key], len(key), label))
    return [label for *_, label in heapq.nsmallest(limit, found)]


def _match_names(index, q, limit):
    """
    Product names starting with q, shortest first. Names of the brand typed come first
    and are not capped; other brands get two entries each so that one does not crowd out the rest.
    """
    keys = index["name_keys"]
    lo, hi = _prefix_slice(keys, q)

    def rank(i):
        key = keys[i]
        return (not (key == q or key.startswith(q + ' ')), len(key), key)

    picked, overflow, per_brand = [], [], Counter()
    for i in heapq.nsmallest(limit * 6, range(lo, hi), key=rank):
        if rank(i)[0]:
            brand = keys[i].split(' ', 1)[0]
            per_brand[brand] += 1
            if per_brand[brand] > 2:
                overflow.append(i)
                continue
        picked.append(i)
    return [index["names"][i] for i in (picked + overflow)[:limit]]


_LETTERS = 'abcdefghijklmnopqrstuvwxyz'


def _one_edit(word):
    """Every string one deletion, swap of neighbours, replacement or insertion away from `word`."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return ({a + b[1:] for a, b in splits if b}
            | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
            | {a + c + b[1:] for a, b in splits if b for c in _LETTERS}
            | {a + c + b for a, b in splits for c in _LETTERS})


def _closest_word(index, word, partial, wide=True):
    """
    The most common known word spelt like `word`, or None. When `partial`, `word` may be
    the first letters of a longer word ("augman" -> "augmentin").
    A known word one edit away wins ("pian" -> "pain"). Otherwise words sharing the first two
    letters are compared first: most typos come later in a word, and that list is far shorter
    than all words with the same first letter. `wide=False` stops there.
    """
    counts = index["word_count"]
    known = [w for w in _one_edit(word) if w in counts and len(w) >= 3]
    if known:
        return max(known, key=lambda w: (counts[w], -len(w)))
    for start in (word[:2], word[0]) if wide else (word[:2],):
        fix = _closest_in(index, word, partial, index["by_start"].get(start, ()))
        if fix:
            return fix
    return None


def _closest_in(index, word, partial, words):
    n = len(word)
    candidates = {}   # text compared with `word` -> the words it stands for
    for w in words:
        if w.startswith(word):
            continue   # a completion, not a correction
        if partial:
            for size in (n - 1, n, n + 1):
                if len(w) >= size:
                    candidates.setdefault(w[:size], []).append(w)
        elif abs(len(w) - n) <= 2:
            candidates.setdefault(w, []).append(w)

    score = {}
    for text in difflib.get_close_matches(word, candidates, n=20, cutoff=_SPELL_CUTOFF):
        ratio = difflib.SequenceMatcher(None, word, text).ratio()
        for w in candidates[text]:
            score[w] = max(score.get(w, 0.0), ratio)
    if not score:
        return None
    # Among nearly equal spellings the more common word wins: "diabetis" -> "diabetes", not "diabetic".
    best = max(score.values())
    return max((w for w, s in score.items() if s >= best - 0.1),
               key=lambda w: (index["word_count"][w], -len(w)))


def correct_spelling(query, index=None):
    """The query with misspelt words fixed, or None when nothing needs fixing."""
    index = index or _catalog.get("suggest")
    words = _normalize(query).split()
    if not index or not words:
        return None
    counts, fixed = index["word_count"], list(words)
    for pos, word in enumerate(words):
        if len(word) < 4 or not word.isalpha() or word in counts:
            continue
        if pos < len(words) - 1:
            fixed[pos] = _closest_word(index, word, partial=False) or word
            continue
        # The last word may still be being typed. When it can still become a real word,
        # only a much more common spelling replaces it, and those are worth a narrow search only.
        lo, hi = _prefix_slice(index["vocab"], word)
        still_possible = index["vocab_totals"][hi] - index["vocab_totals"][lo]
        fix = _closest_word(index, word, partial=True, wide=not still_possible)
        if fix and counts[fix] >= _SPELL_DOMINANCE * still_possible:
            fixed[pos] = fix
    return ' '.join(fixed) if fixed != words else None


def _match_words(index, q, limit):
    """
    The query with its last word completed from words found anywhere in names and conditions,
    most common first. This reaches generic names such as "omeprazole" that start no product name.
    """
    head, _, last = q.rpartition(' ')
    if len(last) < 3:
        return []
    counts, vocab = index["word_count"], index["vocab"]
    lo, hi = _prefix_slice(vocab, last)
    best = heapq.nsmallest(min(limit, 3), range(lo, hi), key=lambda i: (-counts[vocab[i]], vocab[i]))
    # Only words that are not rare and more common than what is typed:
    # "syr" -> "syrup", but "pain" stays "pain".
    floor = max(3, counts.get(last, 0) + 1)
    return [f"{head} {vocab[i]}".strip() for i in best if counts[vocab[i]] >= floor]


def _completions(index, q, limit):
    """
    [(text, kind)]: up to three conditions, then product names, then any other conditions,
    then completed words to fill the list.
    """
    conditions = [(c, "condition") for c in _match_conditions(index, q, limit)]
    names = [(n, "medicine") for n in _match_names(index, q, limit)]
    found = conditions[:3] + names + conditions[3:]
    if len(found) < limit:
        found += [(w, "term") for w in _match_words(index, q, limit)]
    return found[:limit]


def suggest(query, limit=SUGGEST_LIMIT):
    """
    What to offer under the search bar while the user types:
    {"corrected": fixed query or None, "suggestions": [{"text", "kind", "corrected"}]}.
    kind is "condition", "medicine", "term" (a completed word) or "correction" (the fixed
    query itself, when nothing in the data starts with it).
    """
    index = _catalog.get("suggest")
    q = _normalize(query)[:80]
    if not index or len(q) < 2:
        return {"corrected": None, "suggestions": []}
    cache = index["cache"]
    if (q, limit) not in cache:
        if len(cache) > 5000:
            cache.clear()
        cache[q, limit] = _suggest(index, q, limit)
    return cache[q, limit]


def _suggest(index, q, limit):
    result = {"corrected": None, "suggestions": []}
    own = _completions(index, q, limit)
    fixes = []
    fixed = correct_spelling(q, index)
    if fixed:
        result["corrected"] = fixed
        # Typing that matches nothing gets the whole list; otherwise the fixes share it.
        fixes = _completions(index, fixed, limit // 2 if own else limit) or [(fixed, "correction")]

    seen = set()
    for (text, kind), corrected in [(f, True) for f in fixes] + [(o, False) for o in own]:
        key = _normalize(text)
        if key not in seen and len(result["suggestions"]) < limit:
            seen.add(key)
            result["suggestions"].append({"text": text, "kind": kind, "corrected": corrected})
    return result


# The dataset has no ingredient column, so anything the model says about what a brand
# contains is a guess that nobody can check.
_NO_GUESSING = (
    "You have no ingredient list. Never state or guess the active ingredient, drug class or "
    "mechanism from a brand name, even if you think you recognise it. Only when a generic "
    "ingredient name is written out in a product's name, or in the description given for it, "
    "may you discuss that ingredient, and only for that product."
)

# A few descriptions do say what the product contains.
_COMPOSITION = re.compile(
    r"[^.]*\b(?:combination of|contains|composed of|consists of)\b[^.]*\.?", re.IGNORECASE)


def _recorded_composition(description):
    """The sentence of a description that says what the product contains, or ''."""
    match = _COMPOSITION.search(str(description))
    return match.group(0).strip() if match else ""


def _contents_notice(recorded, unknown, advice):
    """
    What the user is told about ingredients, written here rather than left to the model.
    `recorded` holds (name, sentence) pairs quoted from the data.
    """
    if recorded:
        quotes = " ".join(f"The description of {escape(name)} says: \u201c{escape(sentence)}\u201d"
                          for name, sentence in recorded)
        lead = f"<strong>This app has no verified ingredient list.</strong> {quotes}"
    else:
        lead = f"<strong>This app's data does not record what {unknown}.</strong>"
    return f"<p>{lead} {advice}</p>"


_ANALYSIS_PROMPT = (
    "You write the overview for a medicine lookup app. Explain the user's search and the "
    "candidate medicines, which come with the uses the app lists for them. Follow these rules:\n"
    f"1. {_NO_GUESSING}\n"
    "2. Keep your tone empathetic, professional and clear.\n"
    "3. Briefly say what the query indicates, such as a symptom or a product name.\n"
    "4. Compare the candidates using only their listed uses and age group. If a candidate is "
    "listed for something more serious than the user asked about (for example severe pain when "
    "they asked about fever), say so and tell them not to take it without a doctor.\n"
    "5. Do not suggest medicines that are not candidates and do not give a dose.\n"
    "6. List key precautions and when to seek immediate medical attention.\n"
    "7. End with exactly this HTML:\n"
    "   <div class='medical-disclaimer'><strong>Disclaimer:</strong> This is an AI-generated analysis. "
    "Consult a qualified medical practitioner before taking any medication.</div>\n"
    "Format the response with simple HTML tags (<p>, <strong>, <ul>, <li>)."
)

def generate_ai_explanation(query, recommended_meds):
    """
    Generates a structured medical overview explaining the recommendations.
    """
    try:
        llm = _chat_model(0.2)

        # Format candidate medicines for the prompt
        meds_context = ""
        for i, med in enumerate(recommended_meds):
            meds_context += f"{i+1}. Name: {med['name']}\n   Indications: {med['reason']}\n   Description: {med['description']}\n   Age Group: {med['age_group']}\n\n"

        prompt = ChatPromptTemplate.from_messages([
            ("system", _ANALYSIS_PROMPT),
            ("user", "User Search Query: {query}\n\nCandidate Medicines:\n{meds_context}")
        ])

        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"query": query, "meds_context": meds_context})
        recorded = [(med['name'], sentence) for med in recommended_meds
                    if (sentence := _recorded_composition(med['description']))]
        notice = _contents_notice(
            recorded, "these medicines contain",
            "Check the ingredients on the pack and ask a pharmacist or doctor before taking any of them.")
        return notice + sanitize_html(response)
    except Exception as e:
        print(f"Error generating AI explanation: {e}")
        return "<p>AI doctor analysis is currently unavailable. Please consult your physician.</p>"


_SAFETY_PROMPT = (
    "You write safety notes for a medicine lookup app. You are given a product name, the uses "
    "the app lists for it, an age group and, rarely, what its description says it contains.\n"
    f"1. {_NO_GUESSING}\n"
    "2. Otherwise give general precautions for someone considering a medicine for the listed "
    "uses: who should ask a doctor first, what to tell the pharmacist, and warning signs that "
    "need urgent care. Do not describe side effects as belonging to this product.\n"
    "3. Do not suggest other medicines and do not give a dose.\n"
    "4. Provide 3-5 short bullet points, with key risk terms in <strong> tags.\n"
    "5. End with a one-line disclaimer to consult a medical practitioner.\n"
    "Use only simple HTML tags (<p>, <strong>, <ul>, <li>)."
)


def generate_safety_info(medicine_name, df):
    """
    Safety notes for the pop-up. The dataset records uses but has no ingredient column,
    so the notice about contents is built from the data, not by the model.
    """
    rows = df[df['name_norm'] == _normalize(medicine_name)]
    if rows.empty:
        return ("<p>This medicine is not in the app's data, so no safety notes can be shown. "
                "Ask a pharmacist or doctor.</p>")

    name = rows.iloc[0]['name']
    uses = "; ".join(r for r in rows['reason'].unique() if r) or "not recorded"
    age_group = rows.iloc[0]['age_group'] or "not recorded"
    composition = next(filter(None, map(_recorded_composition, rows['description'])), "")
    notice = _contents_notice(
        [(name, composition)] if composition else [], f"{escape(name)} contains",
        f"It lists it for: {escape(uses)}. Check the ingredients on the pack and ask a "
        "pharmacist or doctor before taking it.")

    try:
        llm = _chat_model(0.1)
        prompt = ChatPromptTemplate.from_messages([
            ("system", _SAFETY_PROMPT),
            ("user", "Product name: {name}\nListed uses: {uses}\nAge group: {age_group}{contents}"),
        ])
        chain = prompt | llm | StrOutputParser()
        contents = f"\nIts description says: {composition}" if composition else ""
        details = chain.invoke({"name": name, "uses": uses, "age_group": age_group,
                                "contents": contents})
        return notice + sanitize_html(details)
    except Exception as e:
        print(f"Error generating safety info: {e}")
        return notice + "<p>Further safety notes are unavailable right now.</p>"


def get_recommendations(query, df, embeddings, vector_store):
    """
    Returns a tuple: (matched_df, ai_explanation)
    """
    try:
        matched_df = search_medicines(query, df, vector_store)
        if matched_df.empty:
            return matched_df, None
        recommended_meds = matched_df.head(5).to_dict('records')
        return matched_df, generate_ai_explanation(query, recommended_meds)
    except Exception as e:
        print(f"Error during recommendation: {e}")
        return pd.DataFrame(), None


def get_substitutes(medicine_name, df):
    """
    Gets substitutes for a given medicine.
    """
    substitutes = df[df['name'] == medicine_name][SUB_COLS].head(1)
    return substitutes.values.flatten().tolist()


def get_contextual_recommendations(query, df, embeddings, vector_store, limit=15):
    """
    Medicines for conditions related to the query: one per distinct condition,
    skipping the condition the query itself matched best.
    """
    try:
        found = search_medicines(query, df, vector_store, limit=1)
        if found.empty:
            return pd.DataFrame()
        # For a brand name, look for neighbours of what that brand treats.
        by_name = found.iloc[0]['Match_Label'] in ("Name match", "Similar name")
        seed = found.iloc[0]['reason'] if by_name else query

        profiles = _catalog["profiles"]
        seen = {_normalize(found.iloc[0]['reason'])}
        rows, labels = [], []
        for pid, similarity in _semantic_hits(seed, vector_store, k=80):
            row = profiles[pid]["rows"][0]
            reason = _normalize(df.at[row, 'reason'])
            if reason not in seen:
                seen.add(reason)
                rows.append(row)
                labels.append(_label(similarity))
            if len(rows) >= limit:
                break
        return _result(df, rows, labels) if rows else pd.DataFrame()
    except Exception as e:
        print(f"Error getting contextual recommendations: {e}")
        return pd.DataFrame()


def get_previous_search_recommendations(search_history, df, embeddings, vector_store, limit=10):
    """
    Provides recommendations based on the user's past search queries.
    """
    try:
        found = [search_medicines(q, df, vector_store, limit=3) for q in reversed(search_history[-4:])]
        found = [f for f in found if not f.empty]
        if not found:
            return pd.DataFrame()
        return pd.concat(found).drop_duplicates(subset='name').head(limit)
    except Exception as e:
        print(f"Error getting previous search recommendations: {e}")
        return pd.DataFrame()
