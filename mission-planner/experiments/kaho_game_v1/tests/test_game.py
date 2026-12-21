from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from design import decision_control, frozen, world_for
from evidence import reconcile
from forecast_game import FrozenFlight, KnowledgeTerm, Weights
from game_mission import GameMission
from mission_study import matched
from multi_mission import MultiMission
from scenarios import controls
from solver import TOL, changed, enumerate_game, solve
from study import check_matching


class PotentialTests(unittest.TestCase):
    def test_weighted_full_structure_and_own_mode(self):
        self.assertAlmostEqual(KnowledgeTerm(8., .8, .3).weighted_gain, 4.)
        self.assertEqual(KnowledgeTerm(8., .3, .3).weighted_gain, 0.)
        self.assertEqual(KnowledgeTerm(0., .8, .3).weighted_gain, 0.)
        self.assertAlmostEqual(Weights(.2, .3, .5).potential(-4, 70, 4, 10, 20), .165)
        with self.assertRaises(ValueError):
            Weights(.5, .5, .5)

    def test_progress_integral_matches_independent_step_sweep(self):
        config, world, initial = world_for('default', 991)
        mission = GameMission(config, world, initial, lambda *_: None)
        mission.now = config.deadline_s - 50.
        f = FrozenFlight(mission)
        keys = tuple(world.tasks)[:3]
        base = {keys[0]: mission.now + 25, keys[1]: mission.now + 40}
        assisted = {keys[0]: mission.now + 5, keys[1]: mission.now + 49, keys[2]: config.deadline_s}
        cuts = sorted({mission.now, config.deadline_s, *base.values(), *assisted.values()})
        area = 0.
        for x, y in zip(cuts[:-1], cuts[1:]):
            done = lambda obs: sum(world.tasks[key].weight_wu for key, time in obs.items() if time <= x)
            area += (y - x) * (done(assisted) - done(base))
        self.assertAlmostEqual(f.score(assisted).area - f.score(base).area, area)
        self.assertAlmostEqual(f.score(assisted).q - f.score(base).q, world.tasks[keys[-1]].weight_wu)

    def test_withdrawal_and_potential_identity_over_feasible_profiles(self):
        epoch = decision_control('agents', 3)
        exhaustive, feasible = enumerate_game(epoch)
        self.assertGreater(exhaustive['deviations'], 0)
        self.assertLessEqual(exhaustive['residual'], TOL)
        for profile in feasible:
            for i in range(len(profile)):
                self.assertIn(changed(profile, i, 0), feasible)
        check_matching(epoch, feasible)

    def test_terminates_at_an_equilibrium_without_global_optimality(self):
        epoch = decision_control('agents', 3)
        answer = solve(epoch)
        result, _ = enumerate_game(epoch)
        self.assertIn(answer.profile, result['equilibria'])
        self.assertGreater(result['phi'] - answer.phi, 1e-4)
        self.assertGreater(len(result['equilibria']), 1)
        self.assertEqual(len({move.profile for move in answer.moves}), len(answer.moves))
        self.assertTrue(all(move.phi > move.previous_phi + TOL for move in answer.moves))
        self.assertLessEqual(answer.maximum_profitable, TOL)
        self.assertGreaterEqual(answer.sweeps, 2)
        self.assertEqual(solve(epoch, initial=answer.profile).moves, ())

    def test_diminishing_marginal_gain_can_occur(self):
        epoch = decision_control('agents', 8)
        single = epoch.evaluate((1,0,0,0,0,0,0,0)).phi
        additional = epoch.evaluate((1,1,0,0,0,0,0,0)).phi
        second_alone = epoch.evaluate((0,1,0,0,0,0,0,0)).phi
        self.assertGreater(second_alone, additional - single)

    def test_unreachable_and_zero_contribution_cases(self):
        epoch = decision_control('unreachable', 3)
        self.assertEqual(epoch.actions[-1], (0,))
        zero = decision_control('no_benefit', 3)
        self.assertEqual(solve(zero).profile, zero.zero)
        self.assertEqual(solve(zero).moves, ())

    def test_residual_is_distinct_and_horizon_limited(self):
        epoch = decision_control('agents', 2)
        answer = solve(epoch)
        baseline = dict(epoch.evaluate(epoch.zero).residual)
        result = epoch.evaluate(answer.profile)
        self.assertAlmostEqual(sum(baseline.values()) - sum(w for _, w in result.residual), result.delta_q)
        self.assertTrue(all(w >= 0. for _, w in result.residual))
        ids = [key for _, _, slot in result.decisions for block in slot.blocks for key in block]
        self.assertEqual(len(ids), len(set(ids)))


class MissionTests(unittest.TestCase):
    def test_archive_static_task_ops_and_service_parity(self):
        for label in ('A', 'C', 'E', 'H'):
            case = controls()[label]
            old = MultiMission(case.config, case.world, case.initial, helpers=False,
                               initial_charge=case.options.get('initial_charge')).run()
            new = GameMission(case.config, case.world, case.initial,
                              lambda mission, ids: frozen(mission, ids).evaluate((0,) * len(ids)),
                              initial_charge=case.options.get('initial_charge')).run()
            keys = ('op_start', 'op_end', 'task_done', 'charge_start', 'charge_done', 'replacement_dispatch')
            trace = lambda m: [{k: v for k, v in r.items() if k != 'seq'} for r in m.log.rows if r['event'] in keys]
            self.assertEqual(trace(old), trace(new), label)

    def test_frozen_batch_evaluations_do_not_write_to_mission(self):
        case = controls()['D']
        batches = []

        def select(mission, ids):
            snapshot = (len(mission.log.rows), list(mission.events), deepcopy(mission.ledger.entries),
                        {uid: u.pack.joules for uid, u in mission.vehicles.items()})
            epoch = frozen(mission, ids)
            choice = solve(epoch)
            self.assertEqual(snapshot, (len(mission.log.rows), list(mission.events), mission.ledger.entries,
                                        {uid: u.pack.joules for uid, u in mission.vehicles.items()}))
            batches.append(ids)
            return epoch.evaluate(choice.profile)
        game = GameMission(case.config, case.world, case.initial, select).run()
        self.assertEqual(batches[0], (1, 3))
        self.assertEqual(game.completion_s, 335.)
        self.assertEqual(sum(r['event'] == 'helper_dispatch' for r in game.log.rows), 2)
        self.assertTrue(reconcile(game)[0]['full_geometric_coverage'])

    def test_periodic_wait_energy_and_batch(self):
        case = controls()['D']
        def select(mission, ids):
            epoch = frozen(mission, ids)
            return epoch.evaluate(solve(epoch).profile)
        game = GameMission(case.config, case.world, case.initial, select, period_s=60.).run()
        holds = [r for r in game.log.rows if r['event'] == 'op_end' and r['kind'] == 'coordination_hold']
        self.assertGreaterEqual(len(holds), 2)
        for r in holds:
            self.assertAlmostEqual(r['used_j'], case.config.power_w['waiting'] * r['duration_s'])
        self.assertTrue(any(r['time_s'] == 240. and r.get('players') == [1, 3] for r in game.log.rows
                            if r['event'] == 'field_opportunity'))
        reconcile(game)

    def test_feasible_but_slower_travel_is_rejected(self):
        case = controls()['J']
        examined = []

        def select(mission, ids):
            epoch = frozen(mission, ids)
            if mission.now == 80.:
                self.assertEqual((ids, epoch.actions), ((1,), ((0, 5),)))
                offer = epoch.evaluate((5,))
                self.assertEqual((offer.delta_q, offer.delta_area), (0., -200.))
                self.assertLess(offer.phi, 0.)
                self.assertEqual(solve(epoch).profile, epoch.zero)
                examined.append(offer)
            return epoch.evaluate(epoch.zero)

        mission = GameMission(case.config, case.world, case.initial, select).run()
        self.assertEqual(len(examined), 1)
        self.assertEqual(mission.completion_s, 110.)

    def test_identical_traces_are_reused_only_when_profiles_match(self):
        runs, epochs, _, _ = matched(('test', 'default', 991, 0., None))
        self.assertEqual({r['policy'] for r in runs}, {'B1','B2','B3','B4','B5','B6'})
        by_policy = {r['policy']: r for r in runs}
        for r in runs:
            for policy in r['trajectory_policies'].split('|'):
                self.assertEqual(r['event_trace_sha256'], by_policy[policy]['event_trace_sha256'])
        self.assertTrue(all(row['equilibrium'] for row in epochs if row['policy'] == 'B6'))


if __name__ == '__main__':
    unittest.main()
