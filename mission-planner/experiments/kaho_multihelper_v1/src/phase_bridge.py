"""Read-only imports of the archived mission and retirement engines."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT.parent / 'kaho_mission_v1'
PHASE1 = ROOT.parent / 'kaho_retirement_v1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_files(directory, expected):
    for name, digest in expected.items():
        if sha(directory / name) != digest:
            raise RuntimeError(f'Archived source mismatch: {directory / name}')


def load_phase0():
    evidence = json_file(PHASE0 / 'results/raw/configuration_and_provenance.json')['evidence']
    verify_files(PHASE0 / 'src', evidence['source_sha256'])
    verify_files(PHASE0 / 'configs', {'default.yaml': evidence['configuration_sha256']})
    sys.path.insert(1, str(PHASE0 / 'src'))
    return evidence


PHASE0_EVIDENCE = load_phase0()
