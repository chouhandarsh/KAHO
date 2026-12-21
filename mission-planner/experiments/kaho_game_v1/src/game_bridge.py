"""Import the audited Phase 2A engine without changing the archive."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PHASE2A = ROOT.parent / 'kaho_multihelper_v1'


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


ARCHIVE = read_json(PHASE2A / 'results/raw/verification.json')['source_sha256']
for file, digest in ARCHIVE.items():
    if sha(PHASE2A / file) != digest:
        raise RuntimeError(f'Phase 2A source differs from its verification record: {file}')
sys.path.insert(1, str(PHASE2A / 'src'))
import phase_bridge  # verifies and exposes Phase 0 flight primitives
