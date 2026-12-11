"""
User accounts: a local JSON file, mirrored to a PRIVATE Hugging Face Dataset.

Rules for the mirror:
  * Nothing is uploaded until the remote copy has been pulled and merged once, so a
    failed startup download cannot overwrite real accounts with a stale local file.
  * Nothing is uploaded to a public dataset: the file holds password hashes and
    health-related search history.
  * A single uploader thread does all uploads, so they cannot finish out of order,
    and a rate-limited write is sent later instead of being dropped.
"""
import json
import os
import tempfile
import threading
import time
import uuid

from flask_login import UserMixin
from werkzeug.security import generate_password_hash

_HASH_PREFIXES = ('pbkdf2:', 'scrypt:', 'bcrypt:', '$2b$')


class User(UserMixin):
    def __init__(self, id, username, password_hash, search_history=None):
        self.id = id
        self.username = username
        self.password_hash = password_hash
        self.search_history = search_history if search_history is not None else []


class HFDatasetRemote:
    """users.json inside a Hugging Face Dataset repo (dataset pushes do not rebuild the Space)."""

    def __init__(self, dataset_id: str, token: str):
        self.dataset_id = dataset_id
        self.token = token

    def is_private(self) -> bool:
        from huggingface_hub import HfApi
        return bool(HfApi().dataset_info(self.dataset_id, token=self.token).private)

    def download(self):
        """Return the remote records, or None if the dataset has no users.json yet."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        try:
            path = hf_hub_download(
                repo_id=self.dataset_id, filename='users.json', repo_type='dataset',
                token=self.token, force_download=True,
            )
        except EntryNotFoundError:
            return None
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def upload(self, payload: bytes) -> None:
        from huggingface_hub import HfApi
        HfApi().upload_file(
            path_or_fileobj=payload, path_in_repo='users.json', repo_id=self.dataset_id,
            repo_type='dataset', token=self.token, commit_message='AIOPharmacy: user DB update',
        )


class UserStore:
    def __init__(self, path: str, remote=None, min_interval: float = 30.0):
        self.path = path
        self.remote = remote
        self.min_interval = min_interval
        self._lock = threading.RLock()
        self._pulled = False      # remote copy merged into the local file
        self._blocked = False     # remote is public: never upload
        self._touched = set()     # ids changed by this process; they win over remote
        self._dirty = threading.Event()
        self._urgent = threading.Event()
        self._worker = None

    # ---- local file -------------------------------------------------------

    def _read(self) -> dict:
        """
        Return {id: record}. A corrupt file raises instead of reading as empty,
        because the next write would then erase every account.
        """
        if not os.path.exists(self.path):
            return {}
        with open(self.path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if self._migrate(data):
            self._write(data)
        return data

    @staticmethod
    def _migrate(data: dict) -> bool:
        """Upgrade old integer ids and plain-text passwords in place."""
        changed = False
        for old_id in [k for k in data if k.isdigit()]:
            data[str(uuid.uuid4())] = data.pop(old_id)
            changed = True
        for record in data.values():
            stored = record.get('password', '')
            if not stored.startswith(_HASH_PREFIXES):
                record['password'] = generate_password_hash(stored)
                changed = True
        return changed

    def _write(self, data: dict) -> None:
        """Atomic write: temp file, then os.replace()."""
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=directory, suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)
            os.replace(tmp_path, self.path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def _save(self, data: dict, user_id: str, urgent: bool) -> None:
        self._write(data)
        self._touched.add(user_id)
        if self.remote is not None:
            if urgent:
                self._urgent.set()
            self._dirty.set()

    # ---- public API -------------------------------------------------------

    @staticmethod
    def _to_user(user_id: str, record: dict) -> User:
        return User(user_id, record['username'], record['password'],
                    list(record.get('search_history', [])))

    def get_by_id(self, user_id: str):
        with self._lock:
            record = self._read().get(user_id)
            return self._to_user(user_id, record) if record else None

    def get_by_username(self, username: str):
        with self._lock:
            for user_id, record in self._read().items():
                if record['username'] == username:
                    return self._to_user(user_id, record)
            return None

    def create(self, username: str, password: str):
        """Return (User, None), or (None, error message)."""
        with self._lock:
            data = self._read()
            if any(r['username'] == username for r in data.values()):
                return None, 'Username already exists. Please choose another.'
            user_id = str(uuid.uuid4())
            data[user_id] = {
                'username': username,
                'password': generate_password_hash(password),
                'search_history': [],
            }
            self._save(data, user_id, urgent=True)
            return self._to_user(user_id, data[user_id]), None

    def set_password(self, user_id: str, new_password: str) -> bool:
        with self._lock:
            data = self._read()
            if user_id not in data:
                return False
            data[user_id]['password'] = generate_password_hash(new_password)
            self._save(data, user_id, urgent=True)
            return True

    def set_history(self, user_id: str, history: list) -> bool:
        with self._lock:
            data = self._read()
            if user_id not in data:
                return False
            data[user_id]['search_history'] = list(history)
            self._save(data, user_id, urgent=False)
            return True

    # ---- remote mirror ----------------------------------------------------

    def _pull(self) -> bool:
        """Merge the remote copy into the local file. False if the remote must not be used."""
        if not self.remote.is_private():
            self._blocked = True
            print('[AIOPharmacy] SECURITY: the user dataset is PUBLIC. Sync is disabled. '
                  'Make the dataset private and restart.')
            return False
        remote_data = self.remote.download()
        with self._lock:
            if remote_data is not None:
                self._migrate(remote_data)
                local = self._read()
                merged = dict(remote_data)
                names = {r['username'] for r in remote_data.values()}
                for user_id, record in local.items():
                    if user_id in merged:
                        if user_id in self._touched:
                            merged[user_id] = record
                    elif record['username'] not in names:
                        merged[user_id] = record
                self._write(merged)
                if merged != remote_data:
                    self._dirty.set()
            else:
                self._dirty.set()
            self._pulled = True
        return True

    def sync_once(self) -> bool:
        """Upload the current file. False means "failed, try again later"."""
        if self.remote is None or self._blocked:
            return True
        try:
            if not self._pulled and not self._pull():
                return True
            with self._lock:
                if not self._read():
                    return True   # never replace the remote copy with an empty one
                with open(self.path, 'rb') as f:
                    payload = f.read()
            self.remote.upload(payload)
            return True
        except Exception as e:
            print(f'[AIOPharmacy] Warning: user sync failed, will retry: {e}')
            return False

    def start(self) -> None:
        """Pull once before serving requests, then start the uploader thread."""
        if self.remote is None:
            print('[AIOPharmacy] No DATASET_ID/HF_TOKEN: accounts are stored locally only')
            return
        try:
            self._pull()
        except Exception as e:
            print(f'[AIOPharmacy] Startup user sync failed; uploads wait until a pull succeeds: {e}')
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def _run(self) -> None:
        next_allowed = 0.0
        while True:
            self._dirty.wait()
            delay = next_allowed - time.time()
            if delay > 0:
                self._urgent.wait(delay)   # new accounts/passwords skip the wait
            self._dirty.clear()
            self._urgent.clear()
            if not self.sync_once():
                self._dirty.set()
                time.sleep(self.min_interval)
            next_allowed = time.time() + self.min_interval
