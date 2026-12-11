"""
Rebuild the medicine search index from scratch.

Optional locally (app.py builds the index if it is missing or out of date).
The Dockerfile runs it so the deployed app starts with the index ready.
"""
import shutil
import sys

from recommender import INDEX_DIR, load_model_components

if __name__ == '__main__':
    shutil.rmtree(INDEX_DIR, ignore_errors=True)
    _, _, df = load_model_components()
    if df is None:
        sys.exit("Index build failed (see the error above).")
    print(f"Index stored in '{INDEX_DIR}'. You can now run 'app.py'.")
