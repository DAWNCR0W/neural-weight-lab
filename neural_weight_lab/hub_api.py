"""Plan and install pinned Hub checkpoints without loading remote code."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode, urljoin, urlsplit
from uuid import uuid4

from fastapi import HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from .tensors import TensorWorkspace

_ORIGIN = "https://huggingface.co"
_HOST = "huggingface.co"
_CHUNK = 1024 * 1024
_MIN_FREE = 32 * _CHUNK
_MAX_INDEX = 32 * _CHUNK
_MAX_METADATA = 128 * _CHUNK
_MAX_FILES = 2048
_MAX_PLANS = 32
_MAX_JOBS = 32
_PLAN_SECONDS = 20 * 60
_RECEIPT = ".nwl-hub.json"
_HEX32 = re.compile(r"[0-9a-f]{32}")
_SHA = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}(?:/[A-Za-z0-9_][A-Za-z0-9_.-]{0,95})?")
_REVISION = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
_FILE_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+@=-]{0,159}")
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", re.IGNORECASE)
_SPLIT_GGUF = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf", re.IGNORECASE)
_SHARD_TENSOR = re.compile(r".+-\d+-of-\d+\.safetensors")
_ACTIVE = {"queued", "running"}
_CONFIG = {
    "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
    "special_tokens_map.json", "added_tokens.json", "tokenizer.model", "spiece.model",
    "sentencepiece.bpe.model", "vocab.json", "vocab.txt", "merges.txt", "tekken.json",
    "chat_template.jinja", "chat_template.json", "quantize_config.json",
}


class HubFailure(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class Cancelled(Exception):
    pass


def _repo_id(value):
    if not isinstance(value, str) or not _REPO.fullmatch(value) or "--" in value or ".." in value:
        raise HubFailure(400, "Enter a Hugging Face model ID such as organization/model.")
    if any(part[-1] in ".-" for part in value.split("/")):
        raise HubFailure(400, "Enter a Hugging Face model ID such as organization/model.")
    return value


def _safe_file(value):
    if not isinstance(value, str) or len(value) > 640:
        return False
    parts = value.split("/")
    return 1 <= len(parts) <= 5 and all(
        _FILE_COMPONENT.fullmatch(part) and not part.endswith(".")
        and not _WINDOWS_DEVICE.fullmatch(part.split(".", 1)[0]) for part in parts
    )


def _revision(value):
    if not _REVISION.fullmatch(value) or any(part in {".", ".."} for part in value.split("/")):
        raise HubFailure(400, "Enter a Hub branch, tag or commit SHA.")
    return value


def _auth_token(request):
    # The token is read only from this request or explicit server environment
    # variables. It never goes into a plan, job status or local receipt.
    supplied = request.headers.get("X-HF-Token")
    if supplied is None:
        supplied = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    token = supplied.strip() if supplied else ""
    if len(token) > 512 or any(not 33 <= ord(character) <= 126 for character in token):
        raise HubFailure(400, "The Hugging Face token contains unsupported characters.")
    return token or None


def _allowed_host(url):
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        safe = (parsed.scheme == "https" and parsed.port in {None, 443}
                and parsed.username is None and parsed.password is None)
    except ValueError:
        return None
    if safe and (host == _HOST or host.endswith(".huggingface.co") or host.endswith(".hf.co")):
        return host
    return None


def _no_netrc(request):
    return request


def _remote_problem(status):
    if status in {401, 403}:
        return HubFailure(403, "Hugging Face denied access. Check the model’s access terms and use an approved read token.")
    if status == 404:
        return HubFailure(404, "The model, revision or file is unavailable. Private models require an authorized read token.")
    if status == 429:
        return HubFailure(429, "Hugging Face limited these requests. Wait briefly and try again.")
    return HubFailure(502, "Hugging Face could not serve the requested model files. Try again.")


def _offline():
    return os.getenv("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}


@contextmanager
def _response(url, token, *, method="GET", stop_at_file_redirect=False):
    """Use bounded streaming and send the credential only to the Hub origin."""
    if _offline():
        raise HubFailure(503, "Hub access is disabled by HF_HUB_OFFLINE on this server.")
    try:
        import requests
    except ImportError as exc:
        raise HubFailure(503, "Install the Hub dependencies to search or download models.") from exc

    try:
        with requests.Session() as session:
            for _ in range(5):
                host = _allowed_host(url)
                if host is None:
                    raise HubFailure(502, "The Hub redirected to an unsupported file host.")
                headers = {"User-Agent": "neural-weight-lab", "Accept-Encoding": "identity"}
                if token and host == _HOST:
                    headers["Authorization"] = f"Bearer {token}"
                with session.request(method, url, headers=headers, auth=_no_netrc, allow_redirects=False,
                                     timeout=(5, 15), stream=True) as response:
                    if response.is_redirect:
                        location = urljoin(url, response.headers["Location"])
                        if stop_at_file_redirect and _allowed_host(location) not in {None, _HOST}:
                            yield response
                            return
                        url = location
                        continue
                    if response.status_code != 200:
                        raise _remote_problem(response.status_code)
                    yield response
                    return
            raise HubFailure(502, "The Hub returned too many redirects.")
    except requests.RequestException as exc:
        raise HubFailure(502, "The Hub connection failed or timed out. Check the connection and try again.") from exc


def _json_response(url, token, capacity):
    body = bytearray()
    with _response(url, token) as response:
        for block in response.iter_content(_CHUNK):
            body.extend(block)
            if len(body) > capacity:
                raise HubFailure(422, "The Hub metadata exceeds the supported size.")
    try:
        return json.loads(body)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise HubFailure(502, "Hugging Face sent invalid model metadata.") from exc


def _model_info(repo_id, revision, token):
    url = f"{_ORIGIN}/api/models/{quote(repo_id)}/revision/{quote(revision, safe='')}?blobs=true"
    return _json_response(url, token, _MAX_INDEX)


def _file_url(repo_id, commit, path):
    return f"{_ORIGIN}/{quote(repo_id)}/resolve/{commit}/{quote(path)}"


def _search_models(query, limit, token):
    params = {"limit": limit, "sort": "downloads", "direction": -1}
    if query:
        params["search"] = query
    else:
        params["pipeline_tag"] = "text-generation"
    payload = _json_response(f"{_ORIGIN}/api/models?{urlencode(params)}", token, _MAX_INDEX)
    if not isinstance(payload, list):
        raise HubFailure(502, "Hugging Face returned an invalid search result.")
    result = []
    for model in payload[:limit]:
        if not isinstance(model, dict):
            continue
        try:
            canonical = _repo_id(model.get("id") or model.get("modelId"))
        except HubFailure:
            continue
        tags = model.get("tags")
        result.append({"id": canonical, "downloads": model.get("downloads"), "likes": model.get("likes"),
                       "pipeline_tag": model.get("pipeline_tag"), "private": bool(model.get("private")),
                       "gated": model.get("gated") or False,
                       "tags": [tag[:100] for tag in tags[:64] if isinstance(tag, str)]
                       if isinstance(tags, list) else []})
    return result


@dataclass(frozen=True)
class HubFile:
    path: str
    size: int | None
    sha256: str | None

    def public(self):
        return {"path": self.path, "bytes": self.size}


def _hub_file(item):
    path = item.get("rfilename")
    if not _safe_file(path):
        return None
    lfs = item.get("lfs")
    lfs = lfs if isinstance(lfs, dict) else {}
    size = lfs.get("size", item.get("size"))
    size = size if type(size) is int and 0 <= size < (1 << 53) else None
    digest = lfs.get("sha256", lfs.get("oid"))
    digest = digest if isinstance(digest, str) and _SHA256.fullmatch(digest) else None
    return HubFile(path, size, digest)


def _gguf_selection(name, files):
    if not _safe_file(name) or not name.lower().endswith(".gguf") or name not in files:
        raise HubFailure(400, "Choose one of the GGUF files listed in the plan.")
    match = _SPLIT_GGUF.fullmatch(name)
    if not match:
        return name, [name]
    prefix, _, total = match.groups()
    count = int(total)
    if not 1 <= count <= _MAX_FILES:
        raise HubFailure(422, "The split GGUF has an unsupported number of parts.")
    extension = name[-5:]
    shards = [f"{prefix}-{index:05d}-of-{total}{extension}" for index in range(1, count + 1)]
    if not all(path in files for path in shards):
        raise HubFailure(422, "The Hub revision is missing one or more parts of this GGUF.")
    return shards[0], shards


def _weight_selection(repo_id, commit, files, token):
    if "model.safetensors" in files:
        return ["model.safetensors"]
    indexes = sorted(name for name in files if "/" not in name and name.endswith(".safetensors.index.json"))
    index = next((name for name in indexes if name == "model.safetensors.index.json"), None)
    if index is None and len(indexes) == 1:
        index = indexes[0]
    if index:
        metadata = _json_response(_file_url(repo_id, commit, index), token, _MAX_INDEX)
        weights = metadata.get("weight_map") if isinstance(metadata, dict) else None
        if not isinstance(weights, dict) or not weights:
            raise HubFailure(422, "The SafeTensors index has no valid tensor map.")
        shards = set()
        for path in weights.values():
            if not _safe_file(path) or not path.endswith(".safetensors") or path not in files:
                raise HubFailure(422, "The SafeTensors index references an unsafe or missing shard.")
            shards.add(path)
        return [index, *sorted(shards)]
    names = [name for name in files if "/" not in name and name.endswith(".safetensors")
             and name != "adapter_model.safetensors" and not _SHARD_TENSOR.fullmatch(name)]
    if indexes or len(names) != 1:
        return []
    return names


def _safe_layout(names):
    paths = set()
    parents = set()
    for name in names:
        folded = name.casefold()
        parts = folded.split("/")
        ancestors = {"/".join(parts[:i]) for i in range(1, len(parts))}
        if folded in paths or folded in parents or ancestors & paths:
            raise HubFailure(422, "The model uses conflicting file names on this filesystem.")
        paths.add(folded)
        parents.update(ancestors)


def _install_name(repo_id, commit, gguf):
    identity = hashlib.sha256(f"{repo_id}\n{commit}\n{gguf or ''}".encode()).hexdigest()[:14]
    slug = re.sub(r"[^a-z0-9]+", "-", repo_id.lower()).strip("-")[:84] or "model"
    return f"{slug}--{commit[:12]}--{identity}"


@dataclass(frozen=True)
class Plan:
    id: str
    repo_id: str
    revision: str
    commit: str
    kind: str
    files: tuple[HubFile, ...]
    total: int
    gguf: str | None
    credentials_required: bool
    expires: float

    @property
    def name(self):
        return _install_name(self.repo_id, self.commit, self.gguf)

    @property
    def destination(self):
        return f"hub/{self.name}"


@dataclass
class Job:
    id: str
    plan: Plan
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    status: str = "queued"
    files_done: int = 0
    bytes_done: int = 0
    current_file: str | None = None
    error: str | None = None

    def public(self):
        return {"id": self.id, "repo_id": self.plan.repo_id, "commit": self.plan.commit,
                "destination": self.plan.destination, "kind": self.plan.kind, "gguf_file": self.plan.gguf,
                "files_total": len(self.plan.files), "files_done": self.files_done,
                "bytes_total": self.plan.total, "bytes_done": self.bytes_done,
                "status": self.status, "current_file": self.current_file, "error": self.error,
                "cancel_requested": self.cancel.is_set()}

    def check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled()


def _real_dir(path, *, create=False):
    if create:
        path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise HubFailure(409, f"The managed {path.name} directory is unavailable or is a symbolic link.")
    return path


def _file_limit(path):
    if path.endswith(".safetensors.index.json"):
        return _MAX_INDEX
    if path.endswith((".safetensors", ".gguf")):
        return None
    return _MAX_METADATA


def _length(response):
    value = response.headers.get("Content-Length", "")
    return int(value) if value.isascii() and value.isdigit() and len(value) <= 16 else None


def _download_one(plan, file, output, token, advance, check_cancel):
    expected = file.size
    digest = hashlib.sha256() if file.sha256 else None
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    written = 0
    with _response(_file_url(plan.repo_id, plan.commit, file.path), token) as response:
        check_cancel()
        linked_commit = response.headers.get("X-Repo-Commit")
        if linked_commit and linked_commit != plan.commit:
            raise HubFailure(502, "Hugging Face served a different commit. Refresh the download plan.")
        if _length(response) not in {None, expected}:
            raise HubFailure(502, "A Hub file size changed. Inspect the plan again before retrying.")
        with output.open("xb") as stream:
            for block in response.iter_content(_CHUNK // 4):
                check_cancel()
                written += len(block)
                if written > expected:
                    raise HubFailure(502, "A Hub file exceeded the planned size.")
                stream.write(block)
                if digest is not None:
                    digest.update(block)
                advance(len(block))
            stream.flush()
            os.fsync(stream.fileno())
    if written != expected or (digest is not None and digest.hexdigest() != file.sha256):
        raise HubFailure(502, "A checksum or file size failed verification. Download it again.")


def _validate_staged(directory, plan):
    if plan.kind == "safetensors":
        try:
            with TensorWorkspace(directory):
                pass
        except (ValueError, OSError, RuntimeError) as exc:
            raise HubFailure(422, "The downloaded SafeTensors files do not form a valid checkpoint.") from exc
    else:
        for file in plan.files:
            if not file.path.lower().endswith(".gguf"):
                continue
            with (directory / file.path).open("rb") as stream:
                header = stream.read(24)
            if len(header) != 24 or header[:4] != b"GGUF" or int.from_bytes(header[4:8], "little") not in {2, 3}:
                raise HubFailure(422, "A downloaded GGUF part has an unsupported or invalid header.")


class HubDownloads:
    def __init__(self, lab):
        self.lab = lab
        self.root = lab.models_dir
        self.installed = self.root / "hub"
        self.trash_root = self.root / ".nwl-hub-trash"
        self.staging = self.root / ".nwl-hub-staging"
        self.lock = threading.RLock()
        self.plans = OrderedDict()
        self.jobs = OrderedDict()
        self.closing = False
        self.guard_import_sources = nullcontext

    def plan(self, repo_id, revision, gguf_file, token):
        repo_id, revision = _repo_id(repo_id), _revision(revision)
        info = _model_info(repo_id, revision, token)
        if not isinstance(info, dict) or not isinstance(info.get("sha"), str) or not _SHA.fullmatch(info["sha"]):
            raise HubFailure(502, "The Hub did not provide a pinned commit for this revision.")
        canonical = _repo_id(info.get("id") or info.get("modelId") or repo_id)
        commit = info["sha"]
        siblings = info.get("siblings")
        if not isinstance(siblings, list) or len(siblings) > 20_000:
            raise HubFailure(422, "The Hub did not provide a manageable model file list.")
        files = {}
        for item in siblings:
            file = _hub_file(item) if isinstance(item, dict) else None
            if file is not None:
                if file.path in files:
                    raise HubFailure(422, "The Hub model has repeated file entries.")
                files[file.path] = file
        gguf_files = sorted(file.path for file in files.values() if file.path.lower().endswith(".gguf"))
        gated, private = info.get("gated") or False, bool(info.get("private"))
        protected = bool(gated or private)
        gguf, kind, reason, selected = None, None, None, []
        missing_token = protected and not token
        if gguf_file:
            gguf, selected = _gguf_selection(gguf_file, files)
            kind = "gguf"
        elif not missing_token:
            selected = _weight_selection(canonical, commit, files, token)
            kind = "safetensors" if selected else None
        if kind and protected and token:
            # Gated metadata can be public while the files require approval.
            # Probe the first weight, stopping at the Hub's signed storage URL.
            probe = next((path for path in selected if path.endswith((".safetensors", ".gguf"))), selected[0])
            with _response(_file_url(canonical, commit, probe), token, method="HEAD", stop_at_file_redirect=True):
                pass
        if kind:
            selected.extend(sorted(path for path in _CONFIG if path in files))
            selected.extend(sorted(path for path in files if path.startswith("additional_chat_templates/")
                                   and path.count("/") == 1 and path.endswith(".jinja")))
        if len(selected) > _MAX_FILES:
            raise HubFailure(422, "The checkpoint exceeds the supported number of files.")
        _safe_layout(selected)
        chosen = tuple(files[path] for path in selected)
        unknown = sum(file.size is None for file in chosen)
        total = sum(file.size for file in chosen if file.size is not None)
        free = shutil.disk_usage(self.root).free
        plan = Plan(uuid4().hex, canonical, revision, commit, kind or "", chosen, total, gguf, protected,
                    time.monotonic() + _PLAN_SECONDS) if kind else None
        with self.lock:
            existing = self._matching_receipt(plan) if plan else (False, None, False)
            installed, trash_id, conflict = existing
            if missing_token:
                reason = "Request access on Hugging Face, then enter an approved read token."
            elif not kind:
                reason = ("Select a GGUF file to prepare its download." if gguf_files else
                          "This revision does not expose a supported standalone or indexed SafeTensors checkpoint.")
            elif installed:
                reason = "This exact Hub revision and format is already installed."
            elif trash_id:
                reason = "This exact download is in Trash. Restore it from the library."
            elif conflict:
                reason = "A local directory already uses this download's destination."
            elif unknown:
                reason = "Hugging Face did not report every file size, so disk space cannot be checked."
            elif any(_file_limit(file.path) is not None and file.size > _file_limit(file.path) for file in chosen):
                reason = "A configuration or tokenizer file exceeds the supported size."
            elif total + _MIN_FREE > free:
                reason = "There is not enough free space in the configured models directory."
            if not reason and plan:
                if len(self.plans) >= _MAX_PLANS:
                    self.plans.popitem(last=False)
                self.plans[plan.id] = plan
        return {"plan_id": plan.id if plan and not reason else None, "repo_id": canonical,
                "revision": revision, "commit": commit, "kind": kind, "gguf_file": gguf,
                "gguf_files": [files[name].public() for name in gguf_files[:256]],
                "files": [file.public() for file in chosen], "bytes": total, "unknown_sizes": unknown,
                "free_bytes": free, "destination": plan.destination if plan else None,
                "ready": not reason, "reason": reason, "gated": gated, "private": private,
                "requires_token": missing_token, "installed": installed, "in_trash": bool(trash_id),
                "trash_id": trash_id}

    def _matching_receipt(self, plan):
        if self.installed.is_symlink():
            raise HubFailure(409, "The managed models directory is a symbolic link.")
        destination = self.installed / plan.name
        installed = self._receipt(destination)
        if installed is not None:
            return True, None, False
        if destination.exists() or destination.is_symlink():
            return False, None, True
        for path in self._entries(self.trash_root):
            receipt = self._receipt(path, trashed=True)
            if receipt and receipt["path"] == plan.destination:
                return False, receipt["trash_id"], False
        return False, None, False

    def start(self, plan_id, token):
        with self.lock:
            if self.closing:
                raise HubFailure(409, "The model downloader is closing.")
            plan = self.plans.get(plan_id)
            if plan is None or time.monotonic() >= plan.expires:
                raise HubFailure(409, "The download plan expired. Inspect the model files again.")
            if plan.credentials_required and not token:
                raise HubFailure(403, "Enter an authorized Hugging Face read token to download this model.")
            if any(job.status in _ACTIVE for job in self.jobs.values()):
                raise HubFailure(409, "A Hub download is in progress. Wait for it or cancel it first.")
            if any(self._matching_receipt(plan)):
                raise HubFailure(409, "This destination is installed, in Trash or already in use. Refresh the library.")
            if plan.total + _MIN_FREE > shutil.disk_usage(self.root).free:
                raise HubFailure(409, "There is no longer enough free space for this download.")
            _real_dir(self.installed, create=True)
            _real_dir(self.staging, create=True)
            job = Job(uuid4().hex, plan)
            worker = threading.Thread(target=self._run, args=(job, token), name="nwl-hub", daemon=True)
            job.thread = worker
            if len(self.jobs) >= _MAX_JOBS:
                self.jobs.popitem(last=False)
            self.jobs[job.id] = job
            try:
                worker.start()
            except RuntimeError as exc:
                self.jobs.pop(job.id)
                raise HubFailure(503, "The local download worker could not start. Try again.") from exc
            return job.public()

    def _run(self, job, token):
        plan = job.plan
        outcome, error = "failed", None

        def advance(amount):
            with self.lock:
                job.bytes_done += amount

        try:
            with self.lock:
                job.status = "running"
            with tempfile.TemporaryDirectory(dir=_real_dir(self.staging), prefix=job.id + "-") as stage:
                directory = Path(stage)
                for file in plan.files:
                    job.check_cancel()
                    with self.lock:
                        job.current_file = file.path
                    _download_one(plan, file, directory.joinpath(*file.path.split("/")), token, advance,
                                  job.check_cancel)
                    with self.lock:
                        job.files_done += 1
                job.check_cancel()
                _validate_staged(directory, plan)
                receipt = {"schema": 1, "repo_id": plan.repo_id, "revision": plan.revision,
                           "commit": plan.commit, "kind": plan.kind, "gguf_file": plan.gguf,
                           "path": plan.destination, "bytes": plan.total,
                           "installed_at": datetime.now(timezone.utc).isoformat()}
                (directory / _RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
                with self.lock:
                    job.check_cancel()
                    destination = _real_dir(self.installed) / plan.name
                    if destination.exists() or destination.is_symlink():
                        raise HubFailure(409, "A local folder already occupies the destination.")
                    directory.rename(destination)
                    job.status = outcome = "succeeded"
        except Cancelled:
            outcome = "cancelled"
        except HubFailure as exc:
            error = exc.detail
        except (OSError, MemoryError):
            error = "The download could not be written or verified. Check available disk space and permissions."
        except Exception:
            error = "The download failed unexpectedly. Inspect the model files and try again."
        finally:
            with self.lock:
                if outcome != "succeeded" and job.cancel.is_set():
                    outcome, error = "cancelled", None
                job.status, job.error, job.current_file = outcome, error, None
                job.thread = None

    def close(self):
        with self.lock:
            self.closing = True
            running = []
            for job in self.jobs.values():
                if job.status in _ACTIVE:
                    job.cancel.set()
                    if job.thread is not None:
                        running.append(job.thread)
        for worker in running:
            worker.join(timeout=1)

    def job(self, job_id, *, cancel=False):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise HubFailure(404, "This download job is unavailable.")
            if cancel and job.status in _ACTIVE:
                job.cancel.set()
            return job.public()

    def list_jobs(self):
        with self.lock:
            return [job.public() for job in reversed(self.jobs.values())]

    @staticmethod
    def _entries(root):
        if root.is_symlink():
            raise HubFailure(409, f"The managed {root.name} directory is a symbolic link.")
        if not root.is_dir():
            return []
        result = []
        with os.scandir(root) as entries:
            for index, entry in enumerate(entries):
                if index >= 2048:
                    break
                if entry.is_dir(follow_symlinks=False):
                    result.append(root / entry.name)
        return sorted(result)

    def _receipt(self, directory, *, trashed=False):
        receipt = directory / _RECEIPT
        if directory.is_symlink() or not directory.is_dir() or receipt.is_symlink() or not receipt.is_file():
            return None
        try:
            with receipt.open("rb") as file:
                payload = json.loads(file.read(16_385))
            if not isinstance(payload, dict) or payload.get("schema") != 1:
                return None
            repo = _repo_id(payload.get("repo_id"))
            commit, size = payload.get("commit"), payload.get("bytes")
            kind, gguf = payload.get("kind"), payload.get("gguf_file")
            if (not isinstance(commit, str) or not _SHA.fullmatch(commit) or type(size) is not int or size < 0
                    or kind not in {"safetensors", "gguf"} or (kind == "safetensors" and gguf is not None)
                    or (kind == "gguf" and (not _safe_file(gguf) or not gguf.lower().endswith(".gguf")))):
                return None
            name = _install_name(repo, commit, gguf)
            if payload.get("path") != f"hub/{name}":
                return None
            if (trashed and not _HEX32.fullmatch(directory.name)) or (not trashed and directory.name != name):
                return None
            return {"repo_id": repo, "commit": commit, "kind": kind, "gguf_file": gguf, "path": f"hub/{name}",
                    "bytes": size, "trashed": trashed, "trash_id": directory.name if trashed else None,
                    "installed_at": payload.get("installed_at")}
        except (HubFailure, OSError, ValueError, UnicodeError, RecursionError):
            return None

    def library(self):
        with self.lock:
            installed = [self._receipt(item) for item in self._entries(self.installed)]
            trash = [self._receipt(item, trashed=True) for item in self._entries(self.trash_root)]
            return [item for item in installed + trash if item is not None]

    def trash(self, path):
        segments = path.split("/")
        if len(segments) != 2 or segments[0] != "hub" or not _safe_file(segments[1]):
            raise HubFailure(400, "Only verified Hub downloads can be moved to Trash.")
        with self.lab.idle(), self.lock:
            source = _real_dir(self.installed) / segments[1]
            receipt = self._receipt(source)
            if receipt is None or receipt["path"] != path:
                raise HubFailure(404, "This managed Hub download was not found.")
            workspace = self.lab.workspace
            if workspace is not None and workspace.source.is_relative_to(source):
                raise HubFailure(409, "Open another model before moving the current checkpoint to Trash.")
            with self.guard_import_sources(source):
                trash_id = uuid4().hex
                source.rename(_real_dir(self.trash_root, create=True) / trash_id)
            return {**receipt, "trashed": True, "trash_id": trash_id}

    def restore(self, trash_id):
        with self.lab.idle(), self.lock:
            source = _real_dir(self.trash_root) / trash_id
            receipt = self._receipt(source, trashed=True)
            if receipt is None:
                raise HubFailure(404, "This Hub download was not found in Trash.")
            destination = _real_dir(self.installed, create=True) / receipt["path"].split("/")[1]
            if destination.exists() or destination.is_symlink():
                raise HubFailure(409, "The original download path is in use. Move that item first.")
            source.rename(destination)
            return {**receipt, "trashed": False, "trash_id": None}


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _PlanInput(_Input):
    repo_id: str = Field(min_length=1, max_length=193, strict=True)
    revision: str = Field(default="main", min_length=1, max_length=128, strict=True)
    gguf_file: str | None = Field(default=None, min_length=1, max_length=640, strict=True)


class _DownloadInput(_Input):
    plan_id: str = Field(pattern=r"^[0-9a-f]{32}$", strict=True)


class _TrashInput(_Input):
    path: str = Field(min_length=1, max_length=220, strict=True)


class _RestoreInput(_Input):
    trash_id: str = Field(pattern=r"^[0-9a-f]{32}$", strict=True)


def _http(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except HubFailure as exc:
        raise HTTPException(exc.status, exc.detail) from exc
    except OSError as exc:
        raise HTTPException(409, "The local model library could not be read or updated.") from exc


def register_hub_routes(app, lab):
    manager = HubDownloads(lab)
    app.state.hub_downloads = manager

    @app.get("/api/hub/search")
    def search(request: Request, q: str = Query(default="", max_length=160),
               limit: int = Query(default=20, ge=1, le=40)):
        token = _http(_auth_token, request)
        return {"models": _http(_search_models, q.strip(), limit, token)}

    @app.post("/api/hub/plan")
    def plan(data: _PlanInput, request: Request):
        token = _http(_auth_token, request)
        return _http(manager.plan, data.repo_id.strip(), data.revision.strip(), data.gguf_file, token)

    @app.post("/api/hub/download", status_code=202)
    def download(data: _DownloadInput, request: Request):
        token = _http(_auth_token, request)
        return {"job": _http(manager.start, data.plan_id, token)}

    @app.get("/api/hub/jobs")
    def jobs():
        return {"jobs": manager.list_jobs()}

    @app.get("/api/hub/jobs/{job_id}")
    def job(job_id: str):
        return {"job": _http(manager.job, job_id)}

    @app.post("/api/hub/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return {"job": _http(manager.job, job_id, cancel=True)}

    @app.get("/api/hub/library")
    def library():
        return {"models": _http(manager.library)}

    @app.post("/api/hub/trash")
    def trash(data: _TrashInput):
        return {"model": _http(manager.trash, data.path)}

    @app.post("/api/hub/restore")
    def restore(data: _RestoreInput):
        return {"model": _http(manager.restore, data.trash_id)}
