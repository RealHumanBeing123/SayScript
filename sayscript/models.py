"""The speech models: what is on offer, and downloading one (once; after that SayScript works offline).

The models are the free "Whisper" models by OpenAI, converted for fast use on a normal computer
(the CTranslate2 versions published on Hugging Face).
Bigger model = more accurate and better with accents / noise, but slower and a bigger download.
"""
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import paths
from .media import Cancelled  # one 'stop' signal for everything

ENDPOINT = os.environ.get("SAYSCRIPT_HF_ENDPOINT", "https://huggingface.co").rstrip("/")
WANTED = ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.")   # same list faster-whisper uses


@dataclass(frozen=True)
class ModelInfo:
    key: str
    label: str
    repo: str
    size_mb: int
    speed: str
    translates: bool = True      # can it translate to English?


MODELS = [
    ModelInfo("tiny", "Tiny - very fast, rough", "Systran/faster-whisper-tiny", 75, "about 15x faster than the audio"),
    ModelInfo("base", "Base - fast, okay", "Systran/faster-whisper-base", 145, "about 10x faster than the audio"),
    ModelInfo("small", "Small - good (recommended)", "Systran/faster-whisper-small", 485, "about 4x faster than the audio"),
    ModelInfo("medium", "Medium - very good, slow", "Systran/faster-whisper-medium", 1530, "about as fast as the audio"),
    ModelInfo("turbo", "Turbo - excellent, needs a good computer", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", 1620,
              "about as fast as the audio", translates=False),
    ModelInfo("large-v3", "Large - best, slowest", "Systran/faster-whisper-large-v3", 3090, "slower than the audio"),
]
BY_KEY = {m.key: m for m in MODELS}


def model_dir(key, root=None) -> Path:
    return Path(root or paths.models_dir()) / key


def model_ready(key, root=None) -> bool:
    """True when every file of the model was downloaded completely."""
    folder = model_dir(key, root)
    try:
        done = json.loads((folder / ".complete").read_text(encoding="utf-8"))
        return bool(done) and all((folder / n).is_file() and (folder / n).stat().st_size == s for n, s in done.items()) \
            and (folder / "model.bin").is_file()
    except (OSError, ValueError):
        return False


def _open(url, headers=None, method="GET", timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}, method=method), timeout=timeout)


def remote_files(repo, endpoint=None):
    """[(file name, size in bytes)] of the files we need from a model repository."""
    endpoint = (endpoint or ENDPOINT).rstrip("/")
    with _open(f"{endpoint}/api/models/{repo}?blobs=true", timeout=30) as r:
        siblings = json.loads(r.read().decode("utf-8")).get("siblings", [])
    files = []
    for item in siblings:
        name = item.get("rfilename", "")
        if "/" in name or not name.startswith(WANTED):
            continue
        size = item.get("size")
        if not size:                                   # the listing did not say: ask the file itself
            with _open(f"{endpoint}/{repo}/resolve/main/{name}", method="HEAD", timeout=30) as r:
                size = int(r.headers.get("Content-Length", 0))
        files.append((name, int(size)))
    if not any(n == "model.bin" for n, _ in files):
        raise IOError(f"The model files were not found at {endpoint}/{repo}")
    return files


def download(key, progress=None, cancelled=lambda: False, root=None, endpoint=None):
    """Download a model. Can resume a half-finished download.
    progress(done_bytes, total_bytes, file_name) is called while bytes arrive."""
    info = BY_KEY[key]
    endpoint = (endpoint or ENDPOINT).rstrip("/")
    folder = model_dir(key, root)
    folder.mkdir(parents=True, exist_ok=True)
    files = remote_files(info.repo, endpoint)
    total = sum(s for _, s in files)
    done = 0
    for name, size in files:
        dest = folder / name
        if dest.is_file() and dest.stat().st_size == size:
            done += size
            continue
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        url = f"{endpoint}/{info.repo}/resolve/main/{name}"
        try:
            r = _open(url, {"Range": f"bytes={have}-"} if have else {})
        except urllib.error.HTTPError as e:
            if e.code == 416 and have == size:         # the whole file was already there
                os.replace(part, dest)
                done += size
                continue
            raise
        with r:
            if have and r.status != 206:               # the server ignored the resume request: start over
                have = 0
            with open(part, "ab" if have else "wb") as f:
                got = have
                while True:
                    if cancelled():
                        raise Cancelled()
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if progress:
                        progress(done + got, total, name)
        if part.stat().st_size != size:
            raise IOError(f"{name}: the download stopped early ({part.stat().st_size} of {size} bytes). Run it again to resume.")
        os.replace(part, dest)
        done += size
    (folder / ".complete").write_text(json.dumps(dict(files)), encoding="utf-8")
    if progress:
        progress(total, total, "")
