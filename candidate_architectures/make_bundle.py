"""Pack the code and the train/val data into one file to upload to a GPU server.

    python3 -m candidate_architectures.make_bundle          # -> runs/colab_bundle.tar.gz

Both GitHub repos are private, so this avoids putting a token on the server. The archive keeps the
two-repo folder layout, so `htf/data.py` finds the data unchanged. It has only git-tracked code,
and only the `train` and `val` matches: `test` and `metrica` can't be loaded from it.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
from pathlib import Path

from htf.data import CODE_ROOT, DATA_ROOT, SoccerWindows

REPO = Path(__file__).resolve().parents[1]
CODE = ("htf", "candidate_architectures", "requirements.txt")
TOP, DATA_DIR = "tactical-models", "data-pipeline/exploratory-data-analysis/dfl_metrica"


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "runs" / "colab_bundle.tar.gz"))
    ap.add_argument("--allow-dirty", action="store_true", help="bundle uncommitted changes too")
    args = ap.parse_args(argv)

    dirty = git("status", "--porcelain", "--", *CODE).strip()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"uncommitted changes; commit them or pass --allow-dirty:\n{dirty}")
    files = git("ls-files", "--cached", *(["--others", "--exclude-standard"] if args.allow_dirty else []),
                "--", *CODE).split()
    matches = [k for split in ("train", "val") for k in SoccerWindows(split=split).keys]
    version = f"{git('rev-parse', '--short', 'HEAD').strip()} on {git('branch', '--show-current').strip()}" + (
        " + uncommitted changes" if dirty else "")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for f in files:
            tar.add(REPO / f, f"{TOP}/{f}")
        tar.add(CODE_ROOT / "soccer_dataset.py", f"{DATA_DIR}/soccer_dataset.py")
        for f in ["meta.json", *(f"{k}.npz" for k in matches)]:
            tar.add(DATA_ROOT / f, f"{DATA_DIR}/{f}")
        info = tarfile.TarInfo(f"{TOP}/VERSION")
        info.size = len(version.encode())
        tar.addfile(info, io.BytesIO(version.encode()))
    print(f"{out} ({out.stat().st_size / 1e6:.0f} MB): {len(files)} code files, matches {', '.join(matches)}; {version}")


if __name__ == "__main__":
    main()
