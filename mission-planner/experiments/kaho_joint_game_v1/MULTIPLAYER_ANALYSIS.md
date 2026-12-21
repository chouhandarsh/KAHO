# Multiplayer opportunity analysis

An immediate **review epoch** is a processed decision-time batch. It can have zero feasible participants. A **player with a feasible assignment** has at least one nonzero destination that can be flown under the frozen route forecast and admission rules. A **multi-player opportunity** has at least two such players. A **shared-target opportunity** requires an overlap in their destination sets. Two candidate edges to the same grid need separate slots for both actions to be jointly feasible.

Each evaluation decision records the number of field aircraft available, field candidates with legal assignments, ready reserves, reserves protected for current requests or standby, and admitted reserves. The analysis distinguishes two field helpers, field plus reserve, multiple reserve candidates, and multiple players receiving dispatches. The reserve categories can overlap. For example, a batch with one field helper and two reserves belongs to both field-plus-reserve and multiple-reserve counts.

The field trial is compared with the final joint profile to count field destinations revised after reserve admission. G is also compared with F on the same immutable game even when their live trajectories differ. The code checks that a change from F's profile appears only after the first best-response sweep. The archived Phase 2B audit measures consecutive opportunities as exact event times. Close gaps indicate cases that a waiting or pooling mechanism could have combined. Phase 2C neither pools them nor delays those helpers.

Measured counts, candidate and dispatch distinctions and conditional results are in [RESULTS.md](RESULTS.md), [analysis.json](results/raw/analysis.json) and the [epoch records](results/raw/evaluation_epochs.csv).
