"""Policy adapters and sequential best response for a fixed decision epoch."""
from dataclasses import dataclass
from itertools import product
from random import Random
from time import perf_counter


TOL = 1e-12
POLICIES = ('B1', 'B2', 'B3', 'B4', 'B5', 'B6')


def changed(profile, index, action):
    return (*profile[:index], action, *profile[index + 1:])


@dataclass(frozen=True, slots=True)
class Move:
    player: int
    profile: tuple
    previous_phi: float
    phi: float
    delta_utility: float
    residual: float
    sweep: int


@dataclass(slots=True)
class Answer:
    profile: tuple
    phi: float
    moves: tuple = ()
    sweeps: int = 0
    deviation_checks: int = 0
    maximum_residual: float | None = None
    maximum_profitable: float | None = None
    equilibrium: bool | None = None
    seconds: float = 0.


def unilateral(epoch, profile, index):
    fixed = epoch.evaluate(changed(profile, index, 0))
    if fixed is None:
        raise AssertionError('A feasible profile must admit unilateral withdrawal')
    current = epoch.evaluate(profile)
    for action in epoch.actions[index]:
        if action == profile[index]:
            continue
        candidate = changed(profile, index, action)
        result = epoch.evaluate(candidate)
        if result is not None:
            delta = (result.phi - fixed.phi) - (current.phi - fixed.phi)
            residual = abs(delta - (result.phi - current.phi))
            yield candidate, result, delta, residual


def solve(epoch, policy='B6', *, seed=0, initial=None):
    started = perf_counter()
    profile = epoch.zero if initial is None else initial
    if epoch.evaluate(profile) is None:
        raise ValueError('Starting profile must be feasible')
    moves, seen = [], {profile}
    sweeps = checks = 0
    max_residual = max_profit = equilibrium = None
    if policy == 'B6':
        max_residual = 0.
        while True:
            n = len(moves)
            sweeps += 1
            for index, uid in enumerate(epoch.ids):
                options = list(unilateral(epoch, profile, index))
                checks += len(options)
                max_residual = max(max_residual, *(o[3] for o in options), 0.)
                best = None
                for option in options:
                    if option[2] > TOL and (best is None or option[2] > best[2] + TOL):
                        best = option
                if best is not None:
                    nxt, result, delta, residual = best
                    old_phi = epoch.evaluate(profile).phi
                    if nxt in seen or result.phi <= old_phi + TOL:
                        raise AssertionError('Strict best response repeated or failed to increase the potential')
                    moves.append(Move(uid, nxt, old_phi, result.phi, delta, residual, sweeps))
                    seen.add(nxt)
                    profile = nxt
            if len(moves) == n:
                break
        final = [o for index in range(len(epoch.ids)) for o in unilateral(epoch, profile, index)]
        checks += len(final)
        max_residual = max(max_residual, *(o[3] for o in final), 0.)
        max_profit = max(0., *(o[2] for o in final), 0.)
        equilibrium = max_profit <= TOL
        if not equilibrium:
            raise AssertionError('Termination has a profitable unilateral deviation')
    elif policy in ('B2', 'B3', 'B4', 'B5'):
        rng = Random(seed)
        sweeps = 1
        for index, uid in enumerate(epoch.ids):
            options = list(unilateral(epoch, profile, index))
            checks += len(options)
            if policy == 'B2':
                selected = rng.choice([None, *options])
            else:
                viable = [o for o in options if o[2] > TOL]
                if policy == 'B3':
                    score = lambda o: (-epoch.travel(o[1], uid), -o[0][index])
                elif policy == 'B4':
                    score = lambda o: (epoch.grids[o[0][index]].work, -o[0][index])
                else:
                    score = None
                if score is not None:
                    selected = max(viable, key=score, default=None)
                else:
                    selected = None
                    for option in viable:
                        if selected is None or option[2] > selected[2] + TOL:
                            selected = option
            if selected:
                nxt, result, delta, residual = selected
                moves.append(Move(uid, nxt, epoch.evaluate(profile).phi, result.phi, delta, residual, sweeps))
                profile = nxt
    elif policy != 'B1':
        raise ValueError(f'Unknown operational policy {policy}')
    return Answer(profile, epoch.evaluate(profile).phi, tuple(moves), sweeps, checks, max_residual,
                  max_profit, equilibrium, perf_counter() - started)


def enumerate_game(epoch):
    """Exhaustively verify the induced grid-action game on small cases."""
    feasible = {}
    started = perf_counter()
    for candidate in product(*epoch.actions):
        result = epoch.evaluate(candidate)
        if result is not None:
            feasible[candidate] = result.phi
    pairs, residual = 0, 0.
    equilibria = []
    for profile, here in feasible.items():
        profitable = False
        for index, options in enumerate(epoch.actions):
            withdrawn = changed(profile, index, 0)
            if withdrawn not in feasible:
                raise AssertionError('Enumeration found a failed withdrawal')
            anchor = feasible[withdrawn]
            old_utility = here - anchor
            for action in options:
                other = changed(profile, index, action)
                if other == profile or other not in feasible:
                    continue
                there = feasible[other]
                delta = (there - anchor) - old_utility
                residual = max(residual, abs(delta - (there - here)))
                profitable |= delta > TOL
                pairs += 1
        if not profitable:
            equilibria.append(profile)
    best = min(feasible, key=lambda p: (-feasible[p], p))
    return dict(best=best, phi=feasible[best], feasible=len(feasible), equilibria=equilibria,
                worst_equilibrium_phi=min(feasible[p] for p in equilibria), deviations=pairs,
                residual=residual, seconds=perf_counter() - started), feasible
