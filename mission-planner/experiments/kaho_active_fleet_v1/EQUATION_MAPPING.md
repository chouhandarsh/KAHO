# Manuscript-to-code mapping

The requested `paper/main.tex` path was absent. The latest local manuscript
export, `C:\Users\darsh\Downloads\KAHO (1).zip`, contains the manuscript as
`main.tex`. Its member SHA-256 is
`9ca9f21be31d451c617c2d0319a198229334eaf12fcf3ef208f07381e3282689`.
The ZIP SHA-256 is
`e7923454e720c974f13f87587d708f7243a87a2c721191c0fba666e8b5b97191`.
The copy was read in full. G1–G5 are on lines 194–317, and the deployment
validation and interpretation are on lines 1173–1195. The export was read without
editing or replacing the manuscript.

| Eq. | Manuscript expression | Implementation and interpretation |
|---|---|---|
| G1 | $M(s)=\lceil L_x/s\rceil\lceil L_y/s\rceil$ | [`g1`](src/equations.py), [`grids`](src/environment.py). The rectangular geometry is clipped at its outer edges. Disjoint strips are elementary survey cells. |
| G2 | $\omega_c=A_c/(v_0d_s)+\tau_f A_c\widehat{\rho}_c$, $W_j(0)=\sum_{c\in b_j}\omega_c$ | [`g2`](src/equations.py), [`analytical_grid`](src/run.py). Area is in m², density is in estimated tasks per m², and the output is in WU. One WU is one second at the reference survey speed. |
| G3 | $H_{ij}^E=[E_i(0)-E_{ij}^{\mathrm{out}}-E_{ij}^{\mathrm{ret}}-E_i^{\mathrm{upload}}-E_i^{\mathrm{safe}}]_+/P_i^{\mathrm{survey}}$ | [`g3`](src/equations.py). Inputs are joules and watts. The analytical outbound and return energy use a centroid proxy. The waypoint model computes both legs from their actual endpoints. |
| G4 | $Q_{ij}=r_i\min\{H_{ij}^E,[D_j-T_{ij}^{\mathrm{ready}}]_+\}$ | [`g4`](src/equations.py). The identical UAVs work at 1 WU/s at the reference speed. Readiness uses base-to-centroid time plus setup. The deadline applies to survey completion. Recovery time is separate. |
| G5 | $n_j^{\min}=\lceil W_j(0)/Q_j\rceil$, $N_a(s)=\sum_{j=1}^{M(s)}n_j^{\min}$ | [`g5`](src/equations.py). The ceiling is applied separately per grid. Positive work at zero capacity is infeasible. Zero work requires zero aircraft, including the zero-capacity boundary. |

The positive-part operator $[x]_+$ is $\max(0,x)$. These functions preserve
the manuscript's equations. G5 assumes divisible workload, additive capacities
and feasible concurrent routes. The route checker uses a separate route class
with indivisible strips to test whether the analytical count suffices.

The [overhead diagnostic](MODEL_AUDIT.md#operational-overhead) uses the same G3–G5
functions and a separate workload column. The original G2 workload and fleet
estimate are always saved.
