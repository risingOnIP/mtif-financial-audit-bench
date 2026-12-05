from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

MARKER = ".fab-harbor.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(source: Path, target: Path, hashes: dict[str, str], root: Path) -> None:
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        for child in sorted(source.iterdir()):
            if child.name != ".DS_Store" and not child.name.startswith("~$"):
                copy(child, target / child.name, hashes, root)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    # POSIX separators, so the manifest is the same whichever OS built the tasks.
    hashes[source.relative_to(root).as_posix()] = digest(source)


def copy_inputs(binder: str, target: Path, hashes: dict[str, str], root: Path) -> None:
    source = root / "inputs" / binder
    for folder in ("pbc_package", "direct_to_auditor", "planning"):
        copy(source / folder, target / folder, hashes, root)


# Debian has dropped the dependencies of the pinned libreoffice-calc build; resolve
# packages from the archive as of the dataset release so the pin still installs.
DEBIAN_SNAPSHOT = "20260924T000000Z"
SNAPSHOT_SOURCES = (
    'RUN sed -i -e "s|http://deb.debian.org/debian-security|'
    f'http://snapshot.debian.org/archive/debian-security/{DEBIAN_SNAPSHOT}|" '
    '-e "s|http://deb.debian.org/debian|'
    f'http://snapshot.debian.org/archive/debian/{DEBIAN_SNAPSHOT}|" '
    "/etc/apt/sources.list.d/debian.sources "
    '&& echo "Acquire::Check-Valid-Until false;" > /etc/apt/apt.conf.d/99snapshot'
)


def pin_apt_snapshot(dockerfile: Path) -> None:
    lines = dockerfile.read_text().splitlines()
    index = next((i for i, line in enumerate(lines) if line.startswith("ARG LIBREOFFICE_CALC_VERSION=")), None)
    if index is None:
        return  # Local task images without the dataset's pin build as written.
    lines.insert(index + 1, SNAPSHOT_SOURCES)
    dockerfile.write_text("\n".join(lines) + "\n")


# Terminus-2 drives a tmux session. The sandbox has no network at run time, so tmux
# is installed when the image is built. Every harness gets the same image.
# The tmux version in the dataset-release snapshot (DEBIAN_SNAPSHOT), pinned so rebuilt
# images match; images without the snapshot can't rely on it and get their repo's tmux.
TMUX_VERSION = "3.5a-3"


def _apt_install(package: str) -> str:
    return f"RUN apt-get update && apt-get install -y --no-install-recommends {package} && rm -rf /var/lib/apt/lists/*"


INSTALL_TMUX = _apt_install("tmux")
INSTALL_TMUX_PINNED = _apt_install(f"tmux={TMUX_VERSION}")


def add_tmux(dockerfile: Path) -> str:
    """Install tmux right after the apt snapshot pin (exact version), or after the final FROM.
    Returns the package installed, e.g. ``tmux=3.5a-3``."""
    lines = dockerfile.read_text().splitlines()
    pinned = SNAPSHOT_SOURCES in lines
    install, package = (INSTALL_TMUX_PINNED, f"tmux={TMUX_VERSION}") if pinned else (INSTALL_TMUX, "tmux")
    if install in lines:
        return package
    anchor = lines.index(SNAPSHOT_SOURCES) if pinned else max(
        (i for i, line in enumerate(lines) if line.upper().startswith("FROM ")), default=None)
    if anchor is None:
        raise ValueError(f"No FROM line in {dockerfile}")
    lines.insert(anchor + 1, install)
    dockerfile.write_text("\n".join(lines) + "\n")
    return package


def prepare(tasks: list, root: Path, *, dataset_root: Path | None = None,
            output: Path | None = None) -> Path:
    """Build Harbor tasks into ``output`` (default ``artifacts/harbor``), replacing it
    only after the new build is complete. Give each concurrent job its own ``output``."""
    if not tasks:
        raise ValueError("No tasks to prepare")
    if dataset_root is None:
        dataset_root = tasks[0].paths.task_dir.parent.parent
    output = output or root / "artifacts/harbor"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".harbor-build-", dir=output.parent) as directory:
        staging = Path(directory)
        hashes: dict[str, str] = {}
        image_additions: dict[str, list[str]] = {}
        for task in tasks:
            source = task.paths.task_dir
            target = staging / task.short_name
            copy(source, target, hashes, dataset_root)
            copy_inputs(task.config.metadata["binder"], target / "environment/workspace", hashes, dataset_root)
            rubric = json.loads((source / "tests/rubric.json").read_text())
            template = source / "tests/template.xlsx"
            if not template.is_file():
                template = source / "environment/workspace" / rubric["output"]
            copy(template, target / "tests/template.xlsx", hashes, dataset_root)
            pin_apt_snapshot(target / "environment/Dockerfile")
            image_additions[task.short_name] = [add_tmux(target / "environment/Dockerfile")]
        manifest = {"harbor_version": "0.22.0", "task_version": "1.0.0",
                    "task_ids": [task.short_name for task in tasks],
                    "source_sha256": hashes,
                    # Packages added to each task's image on top of the dataset's Dockerfile.
                    "image_additions": image_additions}
        (staging / MARKER).write_text(json.dumps(manifest, indent=2) + "\n")
        if output.exists():
            shutil.rmtree(output)
        shutil.move(str(staging), output)
    return output
