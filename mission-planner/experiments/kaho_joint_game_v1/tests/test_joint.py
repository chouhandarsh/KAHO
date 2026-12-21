from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from joint_design import control, joint_control
from joint_mission import JointMission
from forecast_game import Epoch, FrozenFlight, Weights
from multi_mission import MultiMission, flatten
from recruitment import ReservePolicy, View, ready_airframes, recruit
from route_projection import prefix
from scenarios import controls, fixture
from solver import TOL, enumerate_game, solve
from uav import State


class RecruitmentTests(unittest.TestCase):
    def test_trial_does_not_mutate_fleet_routes_or_events(self):
        mission, field = control(2, 3)
        def snapshot():
            return (deepcopy(mission.ledger.entries), deepcopy(mission.assignments), list(mission.events),
                    [(u.state, u.point, u.pack.joules, u.sortie) for u in mission.vehicles.values()], len(mission.log.rows))
        prior = snapshot()
        plan = recruit(mission, field)
        answer = solve(plan.view)
        self.assertEqual(prior, snapshot())
        self.assertTrue(plan.admitted)
        self.assertEqual(plan.view.evaluate(plan.view.zero), View(plan.view.epoch, field).evaluate((0, 0)))
        self.assertGreaterEqual(answer.phi, plan.trial.phi - TOL)

    def test_g9a_matches_distinct_forecast_and_zero_deficit_blocks_admission(self):
        normal = joint_control(2, 3)
        epoch = normal.view
        answer = solve(epoch)
        result = epoch.evaluate(answer.profile)
        for j, residual in result.residual:
            ids = tuple(uid for uid, action in zip(epoch.ids, answer.profile) if action == j)
            grid = epoch.grids[j]
            self.assertAlmostEqual(residual, max(0., grid.work - grid.match(ids).score.q))
        keys = [key for _, _, slot in result.decisions for key in flatten(slot.blocks)]
        self.assertEqual(len(keys), len(set(keys)))
        covered = joint_control(1, 2, 'covered')
        self.assertEqual(covered.admitted, ())
        self.assertTrue(all(w <= 1e-8 for _, w in covered.trial_schedule.residual))

    def test_reserve_eligibility_and_zero_action_do_not_launch(self):
        mission, field = control(0, 3)
        uav = mission.vehicles[3]
        uav.state = State.BATTERY_SERVICE
        self.assertNotIn(3, ready_airframes(mission))
        mission.handle('ready', 3)
        self.assertIn(3, ready_airframes(mission))
        mission.vehicles[4].available_s = mission.now + 10
        self.assertNotIn(4, ready_airframes(mission))
        plan = recruit(mission, field)
        prior = [(mission.vehicles[i].state, mission.vehicles[i].sortie) for i in plan.admitted]
        mission.commit_joint(plan.view.evaluate(plan.view.zero), field, plan.admitted)
        self.assertEqual(prior, [(mission.vehicles[i].state, mission.vehicles[i].sortie) for i in plan.admitted])
        self.assertFalse(mission.proactive_away)

    def test_outbound_reserve_launch_uses_real_airframe_and_arrival(self):
        mission, field = control(0, 2)
        plan = recruit(mission, field)
        result = plan.view.evaluate(solve(plan.view).profile)
        observed = len(mission.ledger.completed)
        self.assertEqual(len(result.decisions), 2)
        mission.commit_joint(result, field, plan.admitted)
        for uid, target, slot in result.decisions:
            self.assertIn(uid, mission.proactive_away)
            self.assertEqual(mission.vehicles[uid].sortie, 1)
            mission.advance(uid)
            self.assertEqual(mission.vehicles[uid].operation.kind, 'outbound')
            self.assertGreater(mission.ends[uid], mission.now)
        self.assertEqual(len(mission.ledger.completed), observed)
        self.assertEqual(len(mission.vehicles), mission.config.physical_fleet)

    def test_standby_floor_and_current_retirement_priority(self):
        case = fixture(100, 900, 1, {1: (1,)}, energy=38_000., fleet=4, deadline=500., initial_charge={1: 12_000.})
        mission = JointMission(case.config, case.world, case.initial, lambda *_: None, **case.options)
        mission.attach(1, 1, mission.pending(1), 'initial_dispatch')
        mission.advance(1)
        mission.now = mission.events[0][0]
        mission.drain()
        self.assertEqual(len(recruit(mission, ()).standby), 1)
        self.assertEqual(recruit(mission, (), ReservePolicy(0)).standby, ())
        while not mission.grids[1].retirement_seen:
            mission.now = mission.events[0][0]
            mission.drain()
        plan = recruit(mission, (), ReservePolicy(0))
        self.assertEqual(len(plan.urgent), 1)
        self.assertFalse(set(plan.urgent) & set(plan.admitted))

    def test_simultaneous_field_helpers_are_batched_without_waiting(self):
        case = controls()['D']
        batches = []
        def select(mission, field, causes):
            plan = recruit(mission, field)
            if field:
                batches.append((mission.now, field))
            return plan.view.evaluate(plan.view.zero), plan.admitted
        m = JointMission(case.config, case.world, case.initial, select).run()
        self.assertEqual(batches[0][1], (1, 3))
        self.assertFalse(any(row.get('kind') == 'coordination_hold' for row in m.log.rows))


class GameTests(unittest.TestCase):
    def test_optimized_schedule_preserves_legacy_predictions(self):
        mission, field = control(2, 2)
        queue = mission.assignments[1].queue
        released = queue[-4:]
        del queue[-4:]
        mission.ledger.release(flatten(released), 1)
        mission.update()
        workload = {uid: assignment.queue for uid, assignment in mission.grids[1].active.items()}
        self.assertEqual(MultiMission.grid_forecast(mission, workload, mission.pending(1)),
                         mission.grid_forecast(workload, mission.pending(1)))
        phase2b = Epoch(mission, field, Weights())
        joint_phase = recruit(mission, field)
        field_view = View(joint_phase.view.epoch, field)
        for profile in ((0, 0), (1, 0), (0, 2), (1, 2), (2, 1)):
            self.assertEqual(phase2b.evaluate(profile), field_view.evaluate(profile))
        flight = FrozenFlight(mission)
        for uid in mission.assignments:
            crew = flight.crew(mission, uid)
            _, seen = prefix(flight, crew, crew.queue, can_append=False)
            self.assertEqual(flight.forecast(crew, crew.queue), seen)

    def test_identity_withdrawal_and_local_gap_on_mixed_players(self):
        epoch = joint_control(2, 3).view
        answer = solve(epoch)
        exact, _ = enumerate_game(joint_control(2, 3).view)
        self.assertIn(answer.profile, exact['equilibria'])
        self.assertLessEqual(exact['residual'], TOL)
        self.assertEqual(answer.maximum_profitable, 0.)
        self.assertTrue(all(move.phi > move.previous_phi + TOL for move in answer.moves))
        self.assertGreater(exact['phi'] - answer.phi, 0.)
        self.assertEqual(len({move.profile for move in answer.moves}), len(answer.moves))


if __name__ == '__main__':
    unittest.main()
