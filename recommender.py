"""
Medicine search.

The dataset has ~248k brand rows but only ~1.1k distinct (reason, description)
"profiles". The vector index holds one entry per profile, so it covers every
medicine and still builds in seconds. Brand-name queries are matched on the name.
"""
import difflib
import hashlib
import os
import re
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


# The dataset has no ingredient column, so anything the model says about what a brand
# contains is a guess that nobody can check.
_NO_GUESSING = (
    "You are NOT given any product's ingredients. Never state or guess the active ingredient, "
    "drug class or mechanism from a brand name, even if you think you recognise it. Only when "
    "a generic ingredient name is written out in the product name may you discuss that ingredient."
)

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

_ANALYSIS_NOTICE = (
    "<p><strong>This app's data does not record what these medicines contain.</strong> "
    "Check the ingredients on the pack and ask a pharmacist or doctor before taking any of them.</p>"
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
        return _ANALYSIS_NOTICE + sanitize_html(response)
    except Exception as e:
        print(f"Error generating AI explanation: {e}")
        return "<p>AI doctor analysis is currently unavailable. Please consult your physician.</p>"


_SAFETY_PROMPT = (
    "You write safety notes for a medicine lookup app. You are given a product name, the uses "
    "the app lists for it and an age group.\n"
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
    Safety notes for the pop-up. The dataset records uses but not ingredients, so the
    notice saying so is written here rather than left to the model.
    """
    rows = df[df['name_norm'] == _normalize(medicine_name)]
    if rows.empty:
        return ("<p>This medicine is not in the app's data, so no safety notes can be shown. "
                "Ask a pharmacist or doctor.</p>")

    name = rows.iloc[0]['name']
    uses = "; ".join(r for r in rows['reason'].unique() if r) or "not recorded"
    age_group = rows.iloc[0]['age_group'] or "not recorded"
    notice = (
        f"<p><strong>This app's data does not record what {escape(name)} contains.</strong> "
        f"It lists it for: {escape(uses)}. Check the ingredients on the pack and ask a "
        "pharmacist or doctor before taking it.</p>"
    )

    try:
        llm = _chat_model(0.1)
        prompt = ChatPromptTemplate.from_messages([
            ("system", _SAFETY_PROMPT),
            ("user", "Product name: {name}\nListed uses: {uses}\nAge group: {age_group}"),
        ])
        chain = prompt | llm | StrOutputParser()
        details = chain.invoke({"name": name, "uses": uses, "age_group": age_group})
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
