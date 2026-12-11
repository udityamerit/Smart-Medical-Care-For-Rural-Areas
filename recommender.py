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


def generate_ai_explanation(query, recommended_meds):
    """
    Generates a structured medical overview explaining the recommendations using Gemini.
    """
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

        # Format candidate medicines for the prompt
        meds_context = ""
        for i, med in enumerate(recommended_meds):
            meds_context += f"{i+1}. Name: {med['name']}\n   Indications: {med['reason']}\n   Description: {med['description']}\n   Age Group: {med['age_group']}\n\n"

        prompt = ChatPromptTemplate.from_messages([
            ("system", (
                "You are an expert AI Clinical Pharmacist. Your task is to analyze the user's health query or medicine search "
                "and explain the recommended medicines. Follow these guidelines:\n"
                "1. Keep your tone empathetic, professional, and clear.\n"
                "2. Provide a brief overview of what the query indicates (e.g. identify if it is a symptom like 'fever' or a drug like 'paracetamol').\n"
                "3. Review the provided candidate medicines and explain which ones are the best matches for the symptoms/query and why.\n"
                "4. List key safety warnings, precautions, and when to seek immediate medical attention.\n"
                "5. Always include a prominent standard medical disclaimer at the very end of your response. Use exactly this HTML markup:\n"
                "   <div class='medical-disclaimer'><strong>Disclaimer:</strong> This is an AI-generated analysis. "
                "Consult a qualified medical practitioner before taking any medication.</div>\n"
                "Format the rest of the response using clean, semantic HTML tags (e.g., <p>, <strong>, <ul>, <li>) suitable for rendering directly in a web dashboard."
            )),
            ("user", "User Search Query: {query}\n\nCandidate Medicines:\n{meds_context}")
        ])

        chain = prompt | llm | StrOutputParser()
        response = chain.invoke({"query": query, "meds_context": meds_context})
        return sanitize_html(response)
    except Exception as e:
        print(f"Error generating AI explanation: {e}")
        return "<p>AI doctor analysis is currently unavailable. Please consult your physician.</p>"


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
