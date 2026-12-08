"""Download NASA C-MAPSS turbofan data (FD001-FD004) into data/raw/.

The original NASA PCoE link is no longer served, so this pulls the unmodified
text files from a public GitHub mirror.
"""
from pathlib import Path
import urllib.request

MIRROR = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/"
RAW = Path(__file__).resolve().parent / "raw"


def main(subsets=("FD001", "FD002", "FD003", "FD004")):
    RAW.mkdir(parents=True, exist_ok=True)
    for fd in subsets:
        for kind in ("train", "test", "RUL"):
            name = f"{kind}_{fd}.txt"
            dest = RAW / name
            if dest.exists() and dest.stat().st_size > 0:
                continue
            print("downloading", name)
            urllib.request.urlretrieve(MIRROR + name, dest)
    print("done ->", RAW)


if __name__ == "__main__":
    main()
