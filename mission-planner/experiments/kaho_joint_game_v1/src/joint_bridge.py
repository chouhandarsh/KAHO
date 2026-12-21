"""Import the frozen Phase 2B implementation and its verified dependencies."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PHASE2B = ROOT.parent / 'kaho_game_v1'


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


ARCHIVE = read_json(PHASE2B / 'results/protocol_lock.json')['source_sha256']
for name, digest in ARCHIVE.items():
    if sha(PHASE2B / name) != digest:
        raise RuntimeError(f'Phase 2B source mismatch: {name}')
sys.path.insert(1, str(PHASE2B / 'src'))
import game_bridge  # load and verify the Phase 2A and Phase 0 primitives
