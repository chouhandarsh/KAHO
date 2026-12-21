"""Compile the revised report and verify that copied evidence remains exact."""
import hashlib
import shutil
import sys
from pathlib import Path

import pymupdf

WORKSPACE = Path(__file__).resolve().parents[1]
REPO = WORKSPACE.parent
SOURCE = REPO / "results" / "report"
OUT = WORKSPACE / "results" / "report"
sys.path.insert(0, str(REPO / ".cache" / "report"))
import typst


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for name in ("tables", "figures"):
        (OUT / name).mkdir(exist_ok=True)
        for file in sorted((SOURCE / name).iterdir()):
            if file.is_file():
                target = OUT / name / file.name
                shutil.copyfile(file, target)
                assert fingerprint(file) == fingerprint(target)
    shutil.copyfile(SOURCE / "tables.json", OUT / "tables.json")
    assert fingerprint(SOURCE / "tables.json") == fingerprint(OUT / "tables.json")
    compiled = typst.compile(str(OUT / "KAHO_validation.typ"), root=str(OUT))
    with pymupdf.open(stream=compiled, filetype="pdf") as report:
        assert len(report) == 6
        for page in report:
            text = page.get_text()
            assert len(text) > 600 and "KAHO" in text
            assert all(-1 <= x0 < x1 <= page.rect.width + 1 and
                       -1 <= y0 < y1 <= page.rect.height + 1
                       for x0, y0, x1, y1, *_ in page.get_text("words"))
        text = " ".join(page.get_text() for page in report)
        assert "0.870" in text and "0.295" in text
        assert "0.844" in text and "0.182" in text
        assert "Cross-grid transfer prediction remains unresolved" in text
    (OUT / "KAHO_validation.pdf").write_bytes(compiled)
    print("Built and checked the six-page KAHO validation report")


if __name__ == "__main__":
    main()
