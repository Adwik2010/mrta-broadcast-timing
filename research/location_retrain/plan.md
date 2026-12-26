# Position controls trained for their deployment setting

This local plan of 25 December 2026 precedes the pilot and main runs. The [first location comparison](../location_check/README.md) tuned a single threshold of 0.3 for centered launches under ideal delivery using 192 earlier seeds. Its evaluation on 160 seeds has been seen. A subsequent exploratory check of those scenarios suggested that a wider square could reduce the proximity rule’s advantage on translated launches. All such evidence is development data here. This follow-up is exploratory and has no independent registration timestamp.

## Design and split

Reuse the [previous launch generator](../location_check/study.py) and [simulator](../launch_stress/stress.py). Each seed has a single spread uniform on [0.12, 1]. Center 20 starts in a square of that fractional width or uniformly translate the entire square within the world using stream 18. Hold 40 tasks fixed. Compare ideal one-tick delivery and FIFO serving three broadcasts per tick. Keep all eight common rotations, six frames of eight ticks, 120 offered broadcasts, 1,024 modeled bytes each. Equal offers do not imply equal delivered copies under FIFO.

Run a separate pilot on seeds 169998 and 169999. Then fit on all 160 exposed seeds 160000 through 160159. Independently in each of the four placement and delivery combinations, choose q from 0 to 1 by steps of 0.1 to minimize summed capped waiting across all seeds and rotations. Resolve exact ties toward smaller q. The robot uses floor(8 × rank / 20) if its maximal absolute coordinate deviation from the map center is at most q times the map halfwidth. Otherwise use zero. The endpoints define synchronization and even spacing. Keep every grid point. Hash the plan, simulation code and pilot before calibration and lock all four choices and training data with hashes before fresh evaluation.

Evaluate every seed 170000 through 170159 at both placements and both channels with no further tuning. Compare the chosen position rule for that condition, the original q = 0.3 rule, even spacing and the existing gate that uses its rank slot when two or more peers are within four Euclidean units at launch and zero otherwise. Each specialized control knows which launch distribution and channel applies. It receives no seed-specific spread or translation.

## Analysis

Average rotations within each seed before averaging or resampling. Report absolute outcomes, gate minus each control and refitted position minus each other control. Focus on capped waiting normalized by 40 × 48 and team travel. Also report completion, delivery fraction and mean observed delay. Negative differences favor the first schedule on waiting and travel. Use 10,000 paired draws of whole seeds from NumPy default_rng(170160).integers(0,160,size=(10000,160)), common to every condition. Use pointwise percentile intervals at 2.5% and 97.5% with linear interpolation. These condition on selected thresholds. No correction across contrasts or claims of equivalence. Report null and adverse results.

Check the preceding data where schedules overlap, independently reconstruct queue service, compare ideal runs with the second simulator, verify calibration and bootstrap summaries, and replay the study. Any retrospective cross-fitting checks on exposed scenarios are separate diagnostics.
