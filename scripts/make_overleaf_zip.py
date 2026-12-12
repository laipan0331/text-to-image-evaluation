"""Bundle the paper for Overleaf: main.tex, references.bib, tables/*.tex and figures/*.pdf|png.

    python scripts/make_overleaf_zip.py [--paper docs/paper] [--out promptcraft_paper_overleaf.zip]
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paper", default="docs/paper")
    p.add_argument("--out", default="promptcraft_paper_overleaf.zip")
    a = p.parse_args()
    root = Path(a.paper)
    files = [root / "main.tex", root / "references.bib", *sorted((root / "tables").glob("*.tex")),
             *sorted((root / "figures").glob("*.pdf")), *sorted((root / "figures").glob("*.png"))]
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(root).as_posix())
    print(f"wrote {a.out} ({len(files)} files)")


if __name__ == "__main__":
    main()
