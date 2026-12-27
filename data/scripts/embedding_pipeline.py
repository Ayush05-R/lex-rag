"""Rebuild and verify chunks and embeddings. Stops at the first failed step.

Usage (from the project root):
  uv run python -m data.scripts.embedding_pipeline
"""

import subprocess
import sys

# Each step is what goes after "python -m": module name, then its arguments.
STEPS = [
    ["data.scripts.build_chunks"],
    ["data.scripts.verify_chunks"],
    ["data.scripts.embed_chunks", "train"],
    ["data.scripts.embed_chunks", "dev"],
    ["data.scripts.embed_chunks", "test"],
    ["data.scripts.verify_embeddings"],
]


def run_step(step: list[str]) -> int:
    """Run one step in a separate Python process and return its exit code."""
    return subprocess.run([sys.executable, "-m", *step], check=False).returncode


def run_pipeline(steps: list[list[str]]) -> int:
    """Run the steps in order. Return 0, or the code of the first failure."""
    for number, step in enumerate(steps, start=1):
        name = " ".join(step)
        print(f"\n[{number}/{len(steps)}] {name}", flush=True)
        code = run_step(step)
        if code != 0:
            print(f"\nPipeline FAILED at '{name}' with exit code {code}")
            return code
    return 0


def main() -> None:
    code = run_pipeline(STEPS)
    if code == 0:
        print("\nPipeline succeeded")
    sys.exit(code)


if __name__ == "__main__":
    main()
