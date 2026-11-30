"""Locate and verify release assets without importing the neural models."""

import hashlib
import importlib.util
import json
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def registry():
    return json.loads((ROOT / "assets/manifest.json").read_text())


def valid(path, record):
    return (
        path.is_file()
        and path.stat().st_size == record["size"]
        and digest(path) == record["sha256"]
    )


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")
    return path


def obtain(record, folder, offline=False):
    if record["group"] == "package":
        spec = importlib.util.find_spec("resemblyzer")
        if spec is None:
            raise RuntimeError(
                "Install the evaluation dependencies to obtain Resemblyzer."
            )
        path = Path(spec.origin).parent / "pretrained.pt"
        if not valid(path, record):
            raise ValueError(
                f"Installed Resemblyzer checkpoint failed verification: {path}"
            )
        return path
    path = folder / record["path"]
    if valid(path, record):
        return path
    if offline:
        raise ValueError(f"Missing, incomplete or incorrect checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False
            ) as output:
                temporary = Path(output.name)
                request = urllib.request.Request(
                    record["url"], headers={"User-Agent": "PACE-AC/1.0"}
                )
                with urllib.request.urlopen(request, timeout=90) as response:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
            if not valid(temporary, record):
                raise ValueError("Downloaded bytes differ from the audited checkpoint")
            temporary.replace(path)
            return path
        except (OSError, ValueError) as err:
            if attempt == 2:
                raise RuntimeError(
                    f"Could not verify {record['url']} for {path}: {err}"
                ) from err
            time.sleep(2**attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def canonical(label):
    labels = json.loads((ROOT / "assets/accent_labels.json").read_text())
    value = label.strip().lower()
    if value not in labels:
        raise ValueError(
            f"Unknown target accent {label!r}. Choose from {', '.join(sorted(set(labels.values())))}."
        )
    return labels[value]
