"""Multi-helper disabled integration and archived baseline replay."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from phase_bridge import PHASE0, PHASE1, json_file, sha, verify_files
from config import configuration, load, override
from controls import cases
from geography import make_world
from metrics import measure
from mission import Mission


def records(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def compare_metrics(actual, expected):
    differences = [key for key, value in actual.items() if ('' if value is None else str(value)) != expected[key]]
    if differences:
        raise AssertionError(f'Archived metrics differ: {differences}')


def disabled_phase0(config, world):
    return Mission(config, world).run()


def disabled_phase1(config, world, policy, link, seed):
    from integration import execute
    return execute(config, world, policy, link, seed)


def replay():
    lock = json_file(PHASE1 / 'results/protocol_lock.json')
    verify_files(PHASE1 / 'src', lock['code_sha256'])
    verify_files(PHASE1 / 'configs', {'protocol.yaml': lock['protocol_sha256']})
    sys.path.append(str(PHASE1 / 'src'))
    from policies import POLICIES
    from preservation import Link
    from retirement_metrics import score

    base = load(PHASE0 / 'configs/default.yaml')
    report = []
    with TemporaryDirectory(prefix='kaho_multihelper_replay_') as directory:
        scratch = Path(directory) / 'events.jsonl.gz'

        def verify(mission, stats, expected, archive, phase, case):
            compare_metrics(stats, expected)
            mission.log.write(scratch)
            digest = sha(scratch)
            if sha(archive) != digest or expected.get('event_sha256', digest) != digest:
                raise AssertionError(f'Archived event digest differs: {archive}')
            report.append(dict(phase=phase, case=case, events_sha256=digest, metrics_exact=True, events_exact=True))

        old0 = PHASE0 / 'results'
        for row in records(old0 / 'raw/controls.csv'):
            name = row['case']
            config = cases(base)[name]
            mission = disabled_phase0(config, make_world(config, 0))
            verify(mission, measure(mission), row, old0 / 'events' / f'control_{name}.jsonl.gz', 0, f'control_{name}')
        for row in records(old0 / 'raw/missions.csv'):
            setting, seed = row['setting'], int(row['seed'])
            if setting != 'default' and seed != 0:
                continue
            config = configuration(override(base, base['pilots']['settings'][setting]))
            mission = disabled_phase0(config, make_world(config, seed))
            name = f'{setting}_{seed:02d}'
            verify(mission, measure(mission), row, old0 / 'events' / f'{name}.jsonl.gz', 0, name)
        old1 = PHASE1 / 'results'
        protocol = load(PHASE1 / 'configs/protocol.yaml')
        link = Link(**protocol['link'])
        config = configuration(base)
        for row in records(old1 / 'raw/missions.csv'):
            if row['scenario'] != 'default':
                continue
            seed = int(row['seed'])
            if seed != 31000 and row['policy'] != 'Dynamic-NoKT':
                continue
            mission = disabled_phase1(config, make_world(config, seed), POLICIES[row['policy']], link, seed)
            name = row['event_file']
            verify(mission, score(mission)[0], row, old1 / 'events' / name, 1, name.removesuffix('.jsonl.gz'))
    return report
