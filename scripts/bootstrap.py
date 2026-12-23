"""Fetch the pinned tau2-bench checkout. Standard library only: runs before `uv sync`."""

import subprocess
import sys
from pathlib import Path

URL = "https://github.com/sierra-research/tau2-bench.git"
TAG = "v2.0.0"
COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
DEST = Path(__file__).resolve().parents[1] / "vendor" / "tau2-bench"
REPLAY = "/data/tau2/results/final/*_airline_*_4trials.json"


def git(*args: str, cwd: Path | None = None) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def main(with_replay_data: bool) -> None:
    if not (DEST / ".git").exists():
        DEST.parent.mkdir(parents=True, exist_ok=True)
        git(
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "--branch",
            TAG,
            URL,
            str(DEST),
        )
    patterns = ["/*", "!/data/tau2/results/"]
    if with_replay_data or any((DEST / "data/tau2/results").glob("final/*_airline_*")):
        patterns.append(REPLAY)
    patterns += [
        "!/data/voice/",
        "!/data/tau2/voice_design/",
        "!/data/tau2/domains/banking_knowledge/documents/",
        "!/web/",
        "!/figs/",
    ]
    git("sparse-checkout", "set", "--no-cone", *patterns, cwd=DEST)
    head = git("rev-parse", "HEAD", cwd=DEST)
    if head != COMMIT:
        sys.exit(f"tau2-bench is at {head}, expected {COMMIT}. Delete {DEST} and run this again.")
    print(f"tau2-bench {TAG} ready in {DEST}")


if __name__ == "__main__":
    main("--with-replay-data" in sys.argv[1:])
