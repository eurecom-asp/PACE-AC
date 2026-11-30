"""Audit tracked files, or source files in an unpacked release."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    if (ROOT / ".git").exists():
        names = (
            subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
            .decode()
            .split("\0")
        )
        paths = [ROOT / n for n in names if n]
    else:
        paths = [
            p
            for p in ROOT.rglob("*")
            if p.is_file()
            and not any(
                x.startswith(".")
                and x not in (".github", ".gitignore")
                or x in ("__pycache__",)
                or x.endswith(".egg-info")
                for x in p.relative_to(ROOT).parts
            )
        ]
    forbidden = [
        b"/med" + b"ias/",
        b"/home/" + b"quy/",
        b"/scr" + b"atch/",
        b"/tm" + b"p/",
    ]
    credential = re.compile(
        rb"(?:gh[pousr]_|h[f]_)[A-Za-z0-9]{20,}|-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY-----"
    )
    errors = []
    for p in paths:
        if p.stat().st_size > 5 * 1024**2 or p.suffix in (
            ".wav",
            ".pt",
            ".ckpt",
            ".npy",
            ".npz",
            ".flac",
            ".safetensors",
        ):
            errors.append(str(p.relative_to(ROOT)))
            continue
        b = p.read_bytes()
        if any(s in b for s in forbidden) or credential.search(b):
            errors.append(str(p.relative_to(ROOT)))
    if errors:
        raise SystemExit("Review these files: " + ", ".join(errors))
    print("Public source scan passed.")


if __name__ == "__main__":
    main()
