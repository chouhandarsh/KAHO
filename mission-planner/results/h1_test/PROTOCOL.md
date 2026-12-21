# H1 evaluation protocol frozen after validation

## Boundary

Use the Stage 11 locked manifest. The six test targets are Harvey North, Harvey South, Matthew, Michael, Mexico and Palu. Evaluate only their TEST parents. The existing label-density audit and unlabeled compatibility diagnostics were available before this freeze. No test-target detection scores were used. Preserve model, preprocessing, adapters, checkpoint hashes and thresholds. Do not adapt on TEST. Never use TEST outcomes to select an encoder, performance metric or checkpoint.

## Primary comparisons

Use step 8 and the three saved orders (1729, 2718, 31415). Each target has seven external candidates among the eight grids. Exclude self from external ranking. Evaluate the California source, target's own same-step adapter and each external adapter using strict payload loading. Retain all 126 external rows. Aggregate the three gains per directed pair before primary analysis, yielding 42 pair means. Report all order-specific measurements. Record matches and post-NMS predictions for auditing.

Use COCO building AP50–95 as primary and AP50 as secondary. Score floor 0.001, NMS IoU 0.70, maximum 100 detections per tile, precision and recall at 0.25 confidence and IoU 0.50. Primary gain in percentage points is 100 times donor AP minus source AP in fraction units. For switching report donor minus own AP and donor K minus own K. Use the own checkpoint's acquisition descriptor. Both comparisons are required.

## Compatibility and decisions

Compute the mean of the two diagonal Gaussian KL divergences with the Stage 11 896-dimensional bypassed features, population variances floored at 0.000001 and eight originals per descriptor. Use K = exp(−D/896). Use the validation median external distance 2099.313715698239 as a fixed exploratory cutoff, equivalent to K ≥ 0.09604061945329001 within roundoff. It was based only on two validation directions. Do not claim an optimized threshold. Report the no-switch option when K does not exceed own K separately from the external cutoff. Positive means gain strictly above zero. Report the negative fraction strictly below zero and zero ties separately. Report AUROC, precision and recall for source gain and separately for switching. Undefined denominators remain undefined.

Compute pooled Spearman and Kendall tau-b, per-target ranks, and the mean of defined target correlations. Higher K predicts greater gain. Report exact top-1 and top-3 hit rates (best achievable donor included in the recommended set) and mean top-1 regret in percentage points. Resolve prediction ties by donor identifier and count any exact oracle tie as a hit. Average decisions equally over targets. Include uniform random selection with its exact expected hit rates and regret, and best realized donor as oracle. Other comparators rank by minimum mean Euclidean distance, maximum cosine similarity, minimum squared Fréchet distance with full population covariance via low-rank exact computation, and minimum biased squared Gaussian-kernel MMD using each pair's median squared off-diagonal distance as bandwidth squared. The validation implementation is scripts/12_analysis.py. Compare selection regret and hits to all baselines. No claim of added value over random without lower regret than random. Distinguish the evidence for association, donor selection and threshold performance.

## Uncertainty and limitations

Use 2,000 paired bootstrap draws, seed 12017, resampling spatial groups within each test target and the three donor orders with replacement. Maintain matched images and orders across all compared strategies, recompute pooled AP and ranks per draw and report 95% percentile intervals with counts of undefined draws. Condition on these target events and observed descriptors. Do not treat 126 rows as independent. Repeat excluding both within-Harvey transfers and report per-event sensitivity. The six target grids span five events. Disclose known density ceilings and sensitivity of Matthew distances. Secondary checks include step 2 and 4, descriptor sample sizes 2 and 8, feature dimension, floor, covariance, encoder and detection-cap sensitivity where feasible. Report unavailable analyses explicitly. Never promote a sensitivity setting based on test outcomes. Report up to ten high-K harmful transfers by decreasing K among negative source-gain pairs, retaining fewer when necessary.


## Stage 13 execution record

The text above is the byte-preserved Stage 12 protocol. The locked configuration specifies
step 8, orders 1729, 2718 and 31415, 2,000 draws and seed 12017. The analysis uses the unrounded
cutoff 0.09604061945329001. Tests use native 512-pixel tiles and deterministic FP32 inference.

The primary statistic is the equal-target mean of within-target Spearman correlations against
source-relative AP50–95 gain. The own-relative analysis and the pooled statistics are reported
alongside it. Candidate differences use the same order-specific own comparator. Every model
uses the same sampled groups within a grid and the same order draw across candidate models and
grids. Score ties receive average ranks, prediction selection ties use the donor identifier,
and any exactly tied best donor counts as a hit. The sign classifications use exact gains.
Threshold AUROC uses strictly positive versus strictly negative gains with ties reported
separately. Precision at the stated confidence point and threshold rates remain undefined for
empty denominators. The bootstrap intervals are conditional on the locked donors, descriptors
and target acquisitions. The sensitivity excludes both Harvey directions while keeping all six
targets. Leave-one-event-out removes the target block and holds its remaining candidate pools
fixed. Earlier checkpoint ages and descriptor deletions are secondary checks.
The separate cap diagnostic applies 300 to both inference and evaluation. Feature-layer slices,
variance floors of 10⁻⁷ and 10⁻⁵, OAS covariance and pinned VisDrone backbone scores are
exploratory rerankings with the original AP100 outcomes. None changes the primary setup.
