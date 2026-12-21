# Statistical analysis plan

The study uses independent mission maps as the sampling units. Development
used the original Phase 0 seeds. Final seeds 31000–31029 are disjoint from
those pilots. Every policy in a setting sees the same world, starting fleet
and servicing parameters. Settings reuse the seed IDs to support controlled
sensitivity contrasts. Results across settings are not pooled as additional
independent events.

The default setting compares all nine configurations. The 20 sensitivity
settings change only the declared fields from default and compare the
three dynamic configurations. Reference Phase 0/no-knowledge runs are
reused only when the physical configuration is identical and the link
setting cannot change the engine. Every evaluated row retains its event
path and hash.

The primary threshold contrasts subtract each fixed-lightweight policy from
Dynamic-KAHO with preservation held constant. The same threshold contrasts
without transfer and the within-threshold light-minus-no-transfer contrasts
are factorial diagnostics. Dynamic-KAHO minus Dynamic-NoKT measures the
operational change when adding modeled preservation. Dynamic-KAHO minus
Dynamic-FullModel compares matched payload modes. Dynamic-FullModel minus
Dynamic-NoKT supplies an additional operational reference.

For each outcome report the mean, median, sample standard deviation, and
95% percentile interval from 2,000 resampled mission seeds. Absolute
completion proportions use a 95% Wilson interval, including settings with
zero successes. For contrasts,
form the difference within each seed before resampling. Work-completion and
mission-success differences are in absolute percentage points. Completion
time means condition on success. Paired completion time compares only seeds
where both policies finished, with the matched count reported. The separate
deadline-capped duration includes all seeds by assigning the deadline to
unfinished missions. The two interruption metrics use observed or
deadline-capped intervals and report censoring counts separately. Hundreds
of sorties, landings or gaps within one seed do not inflate uncertainty.

Intervals are descriptive under the synthetic generator and assumptions.
The study uses no post-hoc equivalence margin and makes no equivalence
claim from an interval spanning zero. Multiple sensitivity estimates are
diagnostic. Failures, zero-completion settings and negative differences
remain in the outputs.

[Complete descriptive summaries](results/summary.csv) · [Paired differences](results/paired_differences.csv) · [Failure and skip causes](results/failure_causes.csv)
