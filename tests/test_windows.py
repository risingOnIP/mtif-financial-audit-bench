"""FAB must behave the same on Windows: UTF-8 task files, and OS-independent manifests."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from financial_audit_bench import cli
from financial_audit_bench.benchmark.build import copy


@pytest.mark.parametrize("platform,utf8_mode,reruns", [
    ("win32", 0, True),   # Windows default (cp1252): re-run in UTF-8 mode
    ("win32", 1, False),  # already in UTF-8 mode, e.g. the re-run itself
    ("linux", 0, False),
    ("darwin", 0, False),
])
def test_fab_reruns_in_utf8_mode_only_on_windows(monkeypatch, platform, utf8_mode, reruns):
    calls = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "flags", SimpleNamespace(utf8_mode=utf8_mode))
    monkeypatch.setattr(sys, "argv", ["fab", "run", "--model", "m"])
    monkeypatch.setattr(subprocess, "call", lambda command, env: calls.append((command, env)) or 3)
    monkeypatch.setattr(cli, "main", lambda: calls.append("main"))
    if reruns:
        with pytest.raises(SystemExit) as exit_:
            cli.entry_point()
        [(command, env)] = calls
        assert command == [sys.executable, "-m", "financial_audit_bench.cli", "run", "--model", "m"]
        assert env["PYTHONUTF8"] == "1"
        assert exit_.value.code == 3  # the re-run's exit code is passed on
    else:
        cli.entry_point()
        assert calls == ["main"]


def test_manifest_hashes_use_posix_paths(tmp_path):
    source = tmp_path / "tasks/cash/environment/workspace"
    source.mkdir(parents=True)
    (source / "cash_workpaper.xlsx").write_bytes(b"workbook")
    hashes = {}
    copy(tmp_path / "tasks", tmp_path / "out", hashes, tmp_path)
    assert list(hashes) == ["tasks/cash/environment/workspace/cash_workpaper.xlsx"]
