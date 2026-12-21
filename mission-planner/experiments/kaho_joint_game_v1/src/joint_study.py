"""Run matched policies and record both physical and same-snapshot outcomes."""
from collections import Counter
from dataclasses import asdict
from math import fsum, prod
from time import perf_counter

from joint_design import RULES, inputs
from evidence import reconcile
from game_mission import GameMission
from mission_study import summarize
from solver import TOL, enumerate_game, solve
from design import frozen

from joint_mission import JointMission
from recruitment import ReservePolicy, forecast_covered, recruit


POLICIES = {'A': 'B1', 'B': 'B5', 'C': 'B6', 'D': 'B3', 'E': 'B4', 'F': 'B5', 'G': 'B6'}


def epoch_row(epoch, answer, time, triggers, **details):
    nonzero = [set(actions[1:]) for actions in epoch.actions if len(actions) > 1]
    shared = any(a & b for i, a in enumerate(nonzero) for b in nonzero[i + 1:])
    return dict(time_s=time, causes='|'.join(triggers), profile='|'.join(map(str, answer.profile)),
                players='|'.join(map(str, epoch.ids)), eligible=len(nonzero), shared_target=shared,
                phi=answer.phi, moves=len(answer.moves), sweeps=answer.sweeps, checks=answer.deviation_checks,
                identity_residual=answer.maximum_residual, terminal_deviation=answer.maximum_profitable,
                equilibrium=answer.equilibrium, solver_s=answer.seconds, **details)


def play(job):
    split, setting, seed = job
    config, world, initial = inputs(setting, seed)
    floor = 0 if split == 'floor' else RULES.standby_floor
    rules = ReservePolicy(floor, RULES.max_slots, RULES.slot_blocks)
    groups = ((True, ('G',)),) if split == 'floor' else ((False, ('C', 'A', 'B')), (True, ('G', 'D', 'E', 'F')))
    context = dict(split=split, setting=setting, seed=seed, floor=floor)
    missions, epochs, steps, examples = [], [], [], []
    for joint, candidates in groups:
        remaining = list(candidates)
        while remaining:
            leader = remaining[0]
            shared = set(remaining)
            measured = {name: [] for name in remaining}
            increments = {name: [] for name in remaining}
            oracle_sampled = False

            def select(mission, field, triggers=('field_completion',)):
                nonlocal oracle_sampled
                started = perf_counter()
                if joint:
                    plan = recruit(mission, field, rules)
                    epoch = plan.view
                    before = epoch.evaluate(epoch.zero)
                    reserves = plan.admitted
                    eligible_field = len(plan.eligible_field)
                else:
                    plan = None
                    reserves = ()
                    epoch = frozen(mission, field)
                    eligible_field = sum(len(actions) > 1 for actions in epoch.actions)
                trial_s = perf_counter() - started
                answers = {name: solve(epoch, POLICIES[name]) for name in sorted(shared, key=lambda tag: (tag != leader, tag))}
                main = answers[leader]
                compare = (answers.get('F') or solve(epoch, 'B5')) if leader == 'G' else None
                oracle = None
                if (leader == 'G' and not oracle_sampled and split == 'evaluation' and seed % 200 == 0
                        and sum(len(options) > 1 for options in epoch.actions) >= 2
                        and prod(map(len, epoch.actions)) <= 400):
                    oracle, profiles = enumerate_game(epoch)
                    if main.profile not in oracle['equilibria'] or main.phi not in profiles.values():
                        raise AssertionError('Natural equilibrium failed independent enumeration')
                    oracle_sampled = True
                for name, answer in answers.items():
                    if answer.profile != main.profile:
                        shared.remove(name)
                        continue
                    evaluated = epoch.evaluate(answer.profile)
                    details = dict(field_available=len(field), field_eligible=eligible_field, reserve_admitted=len(reserves),
                                   ready=len(plan.pending_reserve) if plan else 0, urgent=len(plan.urgent) if plan else 0,
                                   standby=len(plan.standby) if plan else 0, field_trial=plan.trial.profile if plan else (),
                                   field_trial_residual_wu=fsum(dict(plan.trial_schedule.residual).values()) if plan else None,
                                   field_trial_deficit_grids=sum(w > 1e-8 for _, w in plan.trial_schedule.residual) if plan else None,
                                   grid_covered_without_extra_wu=forecast_covered(before, epoch) if plan else None,
                                   forecast_covered_wu=forecast_covered(evaluated, epoch) if plan else None,
                                   residual_wu=fsum(w for _, w in evaluated.residual), delta_q=evaluated.delta_q,
                                   delta_area=evaluated.delta_area, recruitment_s=trial_s,
                                   field_change_after_admission=bool(reserves and plan.trial.profile != answer.profile[:len(field)])
                                   if plan else False,
                                   post_first_sweep=any(move.sweep > 1 for move in answer.moves),
                                   differs_F_same_state=answer.profile != compare.profile if name == 'G' else None,
                                   gain_over_F_same_state=answer.phi - compare.phi if name == 'G' else None,
                                   oracle_gap=oracle['phi']-answer.phi if name == 'G' and oracle else None,
                                   oracle_feasible=oracle['feasible'] if name == 'G' and oracle else None,
                                   oracle_checks=oracle['deviations'] if name == 'G' and oracle else None)
                    if name == 'G' and (details['differs_F_same_state'] != details['post_first_sweep']
                                        or details['gain_over_F_same_state'] < -TOL):
                        raise AssertionError('First-sweep result and matched marginal greedy disagree')
                    measured[name].append(epoch_row(epoch, answer, mission.now, triggers, **details))
                    if name in ('C', 'G'):
                        increments[name].extend(dict(epoch=len(measured[name]), step=i, **asdict(move))
                                                for i, move in enumerate(answer.moves, 1))
                result = epoch.evaluate(main.profile)
                return (result, reserves) if joint else result

            mission = (JointMission if joint else GameMission)(config, world, initial, select).run()
            audit, clashes, _ = reconcile(mission)
            common = summarize(mission, audit, shared)
            counts = Counter(r['event'] for r in mission.log.rows)
            triggered_shortages = [r for r in mission.log.rows if r['event'] == 'reserve_shortage']
            retires = [r for r in mission.log.rows if r['event'] == 'battery_retirement']
            common.update(proactive_launches=counts['proactive_reserve_dispatch'], mandatory_launches=counts['replacement_dispatch'],
                          reserve_shortages=len(triggered_shortages), mandatory_requests=counts['replacement_request'],
                          shortages_with_proactive_away=sum(bool(r.get('proactive_away_uids')) for r in triggered_shortages),
                          proactive_retirements=sum(bool(r.get('proactive_sortie')) for r in retires))
            keep_trace = split != 'development' and seed % 200 == 0
            if keep_trace:
                examples.append(dict(policies=sorted(shared), trace_leader=leader, clashes=clashes,
                                     events=[r for r in mission.log.rows if 'task_state' != r['event']],
                                     grids=[asdict(g) for g in world.grids], base=list(config.base_m)))
            for name in sorted(shared):
                rows = measured[name]
                missions.append(dict(**context, policy=name, **common, epochs=len(rows),
                                     single_helper_epochs=sum(r['eligible'] == 1 for r in rows),
                                     multi_player_epochs=sum(r['eligible'] > 1 for r in rows),
                                     multi_field_epochs=sum(r['field_eligible'] > 1 for r in rows),
                                     field_reserve_epochs=sum(r['field_eligible'] > 0 and r['reserve_admitted'] > 0 for r in rows),
                                     multi_reserve_epochs=sum(r['reserve_admitted'] > 1 for r in rows),
                                     competitive_epochs=sum(r['shared_target'] for r in rows),
                                     total_eligible=sum(r['eligible'] for r in rows),
                                     field_reassessments=sum(r['field_change_after_admission'] for r in rows),
                                     post_first_sweep=sum(r['post_first_sweep'] for r in rows),
                                     decisions_changed_vs_F=sum(r['differs_F_same_state'] is True for r in rows),
                                     epoch_solver_s=fsum(r['solver_s'] for r in rows),
                                     recruitment_s=fsum(r['recruitment_s'] for r in rows)))
                epochs.extend(dict(**context, policy=name, epoch=index, **x) for index, x in enumerate(rows, 1))
                steps.extend(dict(**context, policy=name, **x) for x in increments[name])
            remaining = [name for name in remaining if name not in shared]
    return missions, epochs, steps, examples
