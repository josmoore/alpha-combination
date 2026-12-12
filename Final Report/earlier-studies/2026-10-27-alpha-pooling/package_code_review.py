"""Build a source-only review folder and ZIP for the completed experiment.

Run ``python package_code_review.py`` from any directory. The generated folder
contains our scripts and the exact local source revisions used for the signal
pipeline, Slack backtester, and risk model. Market data and .env are excluded.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REPOS = Path(os.environ.get(
    "ALPHA_SOURCE_REPOS", str(HERE.parents[3] / "2026-10-22/iu/work/repos")
))
OUTPUT = HERE / "source-code"
ARCHIVE = HERE / "source-code.zip"
REVISIONS = {
    "sf-data-pipelines-quant": "604784b72d06b2719e3e97c73f1134b0ea892b8a",
    "sf-backtester": "6b5f1f879d9d01b1446fafa26b55b6f43f0e1915",
    "sf-quant-original": "02fecf88f5983de4c1bf6e229fac9a81c3d766d1",
}


def copy_git_source(name: str, destination: Path) -> None:
    """Copy tracked files only after verifying the recorded Git revision."""
    repository = REPOS / ("sf-quant" if name == "sf-quant-original" else name)
    actual = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != REVISIONS[name]:
        raise RuntimeError(f"Unexpected {name} revision: {actual}")
    tracked = subprocess.check_output(
        ["git", "-C", str(repository), "ls-files", "-z"]
    ).split(b"\0")
    for raw in tracked:
        if not raw:
            continue
        relative = Path(os.fsdecode(raw))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe tracked path: {relative}")
        source = repository / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def build() -> None:
    """Replace the generated source snapshot and write its integrity manifest."""
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    authored = OUTPUT / "experiment"
    authored.mkdir(parents=True)
    for source in HERE.iterdir():
        if source.is_file() and (source.suffix in (".py", ".sbatch", ".patch")
                                 or source.name == "README.md"):
            shutil.copy2(source, authored / source.name)

    supporting = OUTPUT / "supporting-research"
    supporting.mkdir()
    for name in ("risk_pilot.py", "optimizers_cluster.py", "smoke_harness.py",
                 "create_status_pdf.py"):
        shutil.copy2(PROJECT / "work" / name, supporting / name)

    dependencies = OUTPUT / "source-dependencies"
    for name in REVISIONS:
        copy_git_source(name, dependencies / name)
    shutil.copytree(
        PROJECT / "work" / "sf-quant-compatible",
        dependencies / "sf-quant-compatible",
        ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "*.pyc",
                                      ".DS_Store", ".env"),
    )

    (OUTPUT / "README.md").write_text(
        "# Source code for the alpha-combination experiment\n\n"
        "Read `experiment/config.py`, then `experiment/experiment.py`, then the "
        "two sensitivity scripts and the SLURM scripts. `experiment/test_core.py` "
        "contains local checks. The experiment folder also includes its full "
        "README and the sf-quant compatibility patch.\n\n"
        "`source-dependencies/sf-backtester` is the Slack-shared backtester. "
        "`source-dependencies/sf-data-pipelines-quant/pipelines/signals.py` "
        "defines the signals. "
        "`sf-quant-compatible` is the patched risk-model source used by the run. "
        "`sf-quant-original` is the matching unmodified source for comparison. "
        "The supporting-research scripts are exploratory checks and status "
        "tools from the same work session.\n\n"
        "The bundle has no market data, portfolio weights, credentials, or `.env`. "
        "Those are separate from the reviewable source. See `MANIFEST.sha256` "
        "for a checksum of each source file.\n\n"
        "## Recorded source revisions\n\n"
        + "".join(f"- `{name}`: `{revision}`\n"
                  for name, revision in REVISIONS.items())
        + "- `sf-quant-compatible`: original revision plus "
          "`experiment/sf_quant_compat.patch`\n"
    )

    manifest = []
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest.append(f"{digest}  {path.relative_to(OUTPUT)}")
    (OUTPUT / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n")

    if ARCHIVE.exists():
        ARCHIVE.unlink()
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT.rglob("*")):
            if path.is_file():
                archive.write(path, Path("source-code") / path.relative_to(OUTPUT))
    print(f"Wrote {OUTPUT} and {ARCHIVE}")


if __name__ == "__main__":
    build()
