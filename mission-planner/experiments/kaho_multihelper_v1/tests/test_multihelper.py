from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from evidence import Leg, reconcile, trajectory_conflicts
from legacy_replay import disabled_phase0
from scenarios import BASE, controls, fixture, seeded
from work_ledger import Status
from controls import cases as phase0_cases
from geography import make_world
from multi_mission import MultiMission


def events(mission, name):
    return [row for row in mission.log.rows if row['event'] == name]


class MultiHelperValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = controls()
        cls.missions = {name: scenario.run() for name, scenario in cls.scenarios.items()}

    def test_A_single_uav_matches_phase0(self):
        mission = self.missions['A']
        original = disabled_phase0(mission.config, mission.world)
        self.assertEqual(mission.ledger.completed, original.completed)
        self.assertEqual(mission.completion_s, 25.)
        self.assertEqual(mission.vehicles[1].used_j, 4000.)
        self.assertEqual(events(mission, 'land')[0]['time_s'], 40.)
        for kind in ('op_start', 'op_end'):
            self.assertEqual(events(mission, kind), [dict(a, seq=b['seq']) for a, b in zip(events(original, kind),
                                       events(mission, kind), strict=True)])

    def test_B_two_concurrent_uavs_own_disjoint_work(self):
        mission = self.missions['B']
        first, second = events(mission, 'initial_dispatch')
        self.assertEqual((first['grid'], second['grid']), (1, 1))
        self.assertFalse(set(first['tasks']) & set(second['tasks']))
        self.assertEqual(mission.completion_s, 75.)
        with_overlap = [leg for leg in reconcile(mission)[2][1] if leg.kind == 'scan']
        self.assertTrue(any(max(a.start_s, b.start_s) < min(a.end_s, b.end_s)
                            for a in with_overlap for b in reconcile(mission)[2][2] if b.kind == 'scan'))

    def test_C_direct_field_help_has_physical_travel_and_benefit(self):
        mission = self.missions['C']
        unfacilitated = self.scenarios['C'].run(helpers=False)
        launch, = events(mission, 'helper_dispatch')
        arrival, = events(mission, 'helper_arrival')
        self.assertEqual((launch['uav'], launch['source_grid'], launch['grid'], launch['sortie']), (1, 1, 2, 1))
        self.assertAlmostEqual(arrival['time_s'] - launch['time_s'], math.sqrt(2) * 10)
        self.assertLess(mission.completion_s, unfacilitated.completion_s)
        self.assertTrue(all(mission.ledger.completed[key][0] >= arrival['time_s'] for key in launch['tasks']))
        incumbent = reconcile(mission)[2][2]
        self.assertTrue(any(leg.start_s < launch['time_s'] < leg.end_s for leg in incumbent))

    def test_D_simultaneous_helpers_both_work(self):
        mission = self.missions['D']
        first, second = events(mission, 'helper_dispatch')
        self.assertEqual(first['time_s'], second['time_s'])
        self.assertEqual([first['uav'], second['uav']], [1, 3])
        self.assertFalse(set(first['tasks']) & set(second['tasks']))
        self.assertEqual({uav for _, uav, _ in mission.ledger.completed.values()}, {1, 2, 3})
        self.assertTrue(all(mission.ledger.completed[k][1] == dispatch['uav']
                            for dispatch in (first, second) for k in dispatch['tasks']))

    def test_E_only_retiring_aircraft_releases_and_no_reserve_is_requested(self):
        mission = self.missions['E']
        retirement, = events(mission, 'battery_retirement')
        self.assertEqual((retirement['uav'], retirement['time_s'], retirement['other_active']), (1, 70., [2, 3]))
        _, _, airborne = reconcile(mission)
        for uid in retirement['other_active']:
            self.assertTrue(any(leg.kind == 'scan' and leg.start_s < 70. < leg.end_s for leg in airborne[uid]))
        self.assertEqual({x['owner'] for x in events(mission, 'task_state') if x['status'] == 'PENDING'}, {1})
        self.assertEqual(len(events(mission, 'residual_covered')), 1)
        self.assertFalse(events(mission, 'replacement_request'))
        self.assertEqual(mission.vehicles[4].sortie, 0)
        self.assertEqual(mission.ledger.completed['G1:0:1'][1], 2)

    def test_F_energy_rejects_helper_that_can_finish_own_grid(self):
        mission = self.missions['F']
        rejected, = events(mission, 'helper_rejected')
        self.assertEqual((rejected['uav'], rejected['reason'], rejected['feasible_plans']), (1, 'energy_or_deadline', 0))
        self.assertGreater(rejected['considered'], 0)
        self.assertFalse(events(mission, 'helper_dispatch'))
        self.assertIsNotNone(mission.completion_s)

    def test_G_revocation_does_not_interrupt_flight_or_credit_work(self):
        mission = self.missions['G']
        canceled, = events(mission, 'helper_arrival_canceled')
        revoked, = events(mission, 'helper_reservation_revoked')
        self.assertEqual((revoked['time_s'], mission.completion_s, canceled['time_s']), (82., 105., 120.))
        self.assertTrue(canceled['target_complete'])
        self.assertEqual(mission.ledger.completed['G5:0:3'], (95., 3, 1))
        self.assertTrue(any(row['uav'] == 1 and row['kind'] == 'helper_transit' and row['time_s'] == 120.
                            for row in events(mission, 'op_end')))

    def test_H_arrival_and_retirement_at_same_clock_time(self):
        mission = self.missions['H']
        arrival, = events(mission, 'helper_arrival')
        retire, = events(mission, 'battery_retirement')
        self.assertEqual((arrival['time_s'], retire['time_s']), (200., 200.))
        self.assertEqual((arrival['grid'], retire['grid']), (5, 5))
        self.assertEqual(retire['other_active'], [1, 6])
        self.assertEqual(mission.ledger.completed['G5:0:7'], (200., 1, 1))
        self.assertFalse(events(mission, 'replacement_dispatch'))

    def test_I_overlapping_requests_are_resolved_by_physical_id(self):
        mission = self.missions['I']
        conflict, = events(mission, 'helper_conflict')
        self.assertEqual((conflict['uav'], conflict['current_owner'], conflict['task']), (3, 1, 'G2:0:8'))
        self.assertEqual(mission.ledger.completed['G2:0:8'][1], 1)
        self.assertEqual(mission.log.rows, self.scenarios['I'].run().log.rows)

    def test_J_feasible_help_rejected_due_to_travel_overhead(self):
        mission = self.missions['J']
        rejected, = events(mission, 'helper_rejected')
        self.assertEqual(rejected['reason'], 'travel_overhead')
        self.assertGreater(rejected['feasible_plans'], 0)
        self.assertFalse(events(mission, 'helper_dispatch'))
        self.assertEqual(mission.completion_s, self.scenarios['J'].run(helpers=False).completion_s)

    def test_independent_log_reconciliation_for_all_controls(self):
        for label, mission in self.missions.items():
            with self.subTest(case=label):
                report, _, _ = reconcile(mission)
                self.assertEqual(report['observations'], len(mission.world.tasks))
                self.assertTrue(report['full_geometric_coverage'])
                self.assertAlmostEqual(report['energy_j'], sum(u.used_j for u in mission.vehicles.values()))
                self.assertTrue(all(t.state == Status.COMPLETED for t in mission.ledger.entries.values()))

    def test_exclusive_reservation_and_started_task_cannot_be_released(self):
        from work_ledger import Ledger

        ledger = Ledger(self.scenarios['A'].world.tasks, lambda *_, **__: None)
        first, second = ledger.tasks
        ledger.reserve([first], 1)
        with self.assertRaises(ValueError):
            ledger.reserve([second, first], 2)
        self.assertEqual(ledger.entries[second].state, Status.PENDING)
        ledger.begin(first, 1)
        with self.assertRaises(ValueError):
            ledger.release([first], 1)
        with self.assertRaises(ValueError):
            ledger.finish(first, 2, 0., 1)

    def test_servicing_serializes_one_charger_and_releases_same_airframe(self):
        mission = self.missions['E']
        starts = events(mission, 'charge_start')
        stops = events(mission, 'charge_done')
        self.assertEqual([s['uav'] for s in starts], [1, 3, 2])
        self.assertEqual([s['time_s'] for s in starts], [75., 190., 220.])
        for start, stop in zip(starts, stops, strict=True):
            self.assertEqual(start['charging_pack'], stop['charging_pack'])
            self.assertEqual(stop['time_s'] - start['time_s'], 30.)
        c = phase0_cases(BASE)['D']
        replay = MultiMission(c, make_world(c, 0), {1: (1,)}, helpers=False).run()
        self.assertEqual(replay.vehicles[1].sortie, 2)
        self.assertEqual(replay.ledger.completed['G1:0:2'][1:], (1, 2))
        self.assertLess(events(replay, 'battery_retirement')[0]['time_s'], events(replay, 'replacement_dispatch')[0]['time_s'])
        reconcile(replay)

    def test_deadline_boundary_and_infeasible_mission(self):
        a = self.scenarios['A']
        exact = replace(a, config=replace(a.config, deadline_s=25.)).run()
        failed = replace(a, config=replace(a.config, deadline_s=4.)).run()
        self.assertEqual(exact.completion_s, 25.)
        self.assertIsNone(failed.completion_s)
        self.assertEqual(len(failed.ledger.completed), 0)
        self.assertEqual(events(failed, 'mission_deadline')[0]['unfinished'], 2)
        self.assertFalse(events(failed, 'initial_dispatch'))
        reconcile(exact)
        reconcile(failed)

    def test_partial_cell_replacement_only_runs_unfinished_followup(self):
        mission = fixture(100, 200, 1, {1: (1,)}, fleet=2, energy=20_000.,
                          initial_charge={1: 5_500.}, followups=(('G1:0:0', 0., 0.),)).run()
        replacement, = events(mission, 'replacement_dispatch')
        self.assertEqual(replacement['tasks'], ['B1', 'G1:0:1'])
        self.assertEqual(mission.ledger.completed, {'G1:0:0': (5., 1, 1), 'B1': (30., 2, 1),
                                                   'G1:0:1': (50., 2, 1)})
        reconcile(mission)

    def test_trajectory_crossing_detected_independently_of_task_ids(self):
        a = Leg(1, 1, 'scan', 0., 2., (0., 0.), (2., 2.))
        b = Leg(2, 2, 'scan', 0., 2., (0., 2.), (2., 0.))
        hits, closest = trajectory_conflicts({1: [a], 2: [b]}, 1., (0., 0.))
        self.assertEqual(closest, 0.)
        self.assertEqual(hits[0]['closest_s'], 1.)
        self.assertFalse(hits[0]['at_base'])
        self.assertEqual(trajectory_conflicts({1: [a], 2: [replace(b, start_s=2., end_s=4.)]}, 1., (0., 0.)), ([], None))

    def test_seeded_nearest_feasible_reproducibility(self):
        first, repeat = seeded(290).run(), seeded(290).run()
        self.assertEqual(first.log.rows, repeat.log.rows)
        self.assertTrue(events(first, 'helper_dispatch'))
        report, _, _ = reconcile(first)
        self.assertTrue(report['energy_guard_passed'])
        self.assertEqual(len(first.world.grids), 4)


if __name__ == '__main__':
    unittest.main()
