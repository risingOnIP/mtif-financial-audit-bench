"""Which FAB code a run used, recorded in run.json so before/after comparisons can check it."""

from __future__ import annotations

import hashlib
import subprocess
from importlib import metadata
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
# Dependencies that change agent behaviour (routing, retries, harness loops) without a FAB commit.
TRACKED_DEPENDENCIES = ("harbor", "litellm", "openai")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_version(package: Path = PACKAGE_DIR) -> dict:
    """The FAB code a run used: git commit, whether (and how) the package source differed from it,
    hashes of the audit agent's prompt and code (the usual change under test), and dependency
    versions. Git fields are null unless the package is a tracked part of a git checkout."""
    def read(path: Path) -> str | None:
        # Windows checkouts (core.autocrlf) store CRLF; hash LF so the same commit hashes the
        # same on every machine.
        return _sha256(path.read_bytes().replace(b"\r\n", b"\n")) if path.is_file() else None

    def git(*command: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(package), *command], capture_output=True, text=True,
                                  timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout if done.returncode == 0 else None

    # A copy installed into an ignored .venv inside a checkout is not that checkout's code.
    tracked = git("ls-files", "--error-unmatch", "cli.py") is not None
    commit = (git("rev-parse", "HEAD") or "").strip() or None if tracked else None
    dirty = diff_sha256 = None
    if commit:
        diff, untracked = git("diff", "HEAD", "--", "."), git("ls-files", "--others", "--exclude-standard", "--", ".")
        if diff is not None and untracked is not None:
            dirty = bool(diff or untracked)
            # Tells apart two dirty runs at the same commit with different edits, including the
            # contents of new files, not only their names.
            new_files = "".join(f"\0{name}\0{read(package / name) or ''}" for name in untracked.splitlines())
            diff_sha256 = _sha256((diff + new_files).encode()) if dirty else None
    root = (git("rev-parse", "--show-toplevel") or "").strip() if commit else ""
    lock = Path(root) / "uv.lock" if root else package.parents[1] / "uv.lock"

    def installed(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return {"git_commit": commit, "git_dirty": dirty, "dirty_diff_sha256": diff_sha256,
            "prompt_sha256": read(package / "benchmark/prompts.txt"),
            "agent_sha256": read(package / "benchmark/agent.py"),
            "deps": {**{name: installed(name) for name in TRACKED_DEPENDENCIES}, "uv_lock_sha256": read(lock)}}
