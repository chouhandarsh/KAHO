"""Build a local research archive without imagery, weights or prediction arrays."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
out=Path("results/report")
files=[Path(n) for n in ("README.md","RESULTS.md","EXPERIMENT_LOG.md")]
for folder,pattern in [("scripts","*.py"),("tests","*.py"),("configs","*.yaml")]:
    files.extend(Path(folder).glob(pattern))
files.extend(p for p in out.rglob("*") if p.suffix in {".md",".typ",".tex",".png",".pdf",".json"})
for name in ("source_training","similarity","continual_tta","knowledge_transfer","replacement","transfer/splits"):
    files.extend(p for p in (Path("results")/name).glob("*") if p.suffix in {".json",".csv",".pdf",".png"})
bundle=out/"KAHO_research_bundle.zip"
with ZipFile(bundle,"w",ZIP_DEFLATED) as z:
    hashes=[]
    for p in sorted(set(files)):
        data=p.read_bytes()
        z.writestr(p.as_posix(),data)
        hashes.append(sha256(data).hexdigest()+"  "+p.as_posix())
    z.writestr("SHA256SUMS.txt","\n".join(hashes)+"\n")
with ZipFile(bundle) as z:
    if z.testzip() is not None:
        raise ValueError("Archive integrity failure")
    for line in z.read("SHA256SUMS.txt").decode().splitlines():
        digest,name=line.split("  ",1)
        if sha256(z.read(name)).hexdigest()!=digest:
            raise ValueError(name)
    print(len(hashes),"files verified",bundle.stat().st_size,"bytes")
