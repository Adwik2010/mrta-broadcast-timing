# A binary proximity observation at launch

This local plan was recorded on 25 December 2026 UTC before running the main seeds. The experiment follows the earlier reservation results and the construction in Proposition 1. Four separate seeds 129990–129993 were used for implementation checks only. The pilot printed counts of runs and passed checks. No pilot summaries were used to choose rules, and no pilot observations enter the estimates. The hash record is local and has no independent timestamp.

## Design

Use all 240 seeds 130000–130239. For each seed, use the uniform start and task streams of `src.model.scenario` in a square of side 12√20. Its stream 6 draws a permutation of ranks 0 through 19. Rescale the same 20 initial positions about the center by factors 0.12, 0.25, 0.50, 0.75 and 1. Retain the same 40 task positions and ranks at every spread. Keep anchored earliest-commitment reservations from `experiments.follow.reserve`, ideal one-tick transport, unit speed, period 8, horizon 48 and separate point robots that may overlap. Each sender publishes its current claim and known completions in a modeled 1,024-byte envelope once per frame, including when idle.

Each robot obtains one ideal, noiseless Boolean observation at tick zero. It is true if at least two **other** robots are within Euclidean distance 4, including the boundary. Four units equal half a period of travel. The threshold of two peers is motivated by the possible presence of multiple competing claimants. Nearby robots need not want the same task. No task assignment, layout label, team count of positive flags, or peer positions are supplied to the scheduling rule.

* The gate uses offset floor(8 × rank / 20) if the bit is true and zero otherwise. This offset is fixed before the first decision. An even rank slot can itself be zero.
* Even always uses the rank slot. Sync always uses zero. These baselines need no proximity observation. The gate assumes the same rank initialization as even.
* Descriptive controls retain the two-peer threshold and use range 2 or 8. A fourth rule permutes range-4 flags across robot IDs with a single NumPy `default_rng([seed, 13]).permutation(20)` reused across spreads and rotations. This control preserves the count of positives. It can change slot counts by changing which ranks take the even slot. It is an offline comparison.

Add a common rotation 0 through 7 modulo 8 to **every** offset in each of the six rules. Evaluate all 57,600 runs. Retain all outcomes with no exclusions, retuning, reselection or stopping on results. Scenarios are paired across all conditions. The 960 pilot runs include comparisons against the independent general kernel for all phases and against its public baseline interface at the two endpoint spreads.

## Estimation

Waiting loss is the sum of first service times capped at 48 divided by 40 × 48. Lower is better. Average over eight rotations per seed, rule and spread. Average the two endpoint means equally within each seed, assigning 50% to 0.12 and 50% to 1. The primary family consists of gate minus even and gate minus sync waiting loss for this mixture. Negative differences favor the gate. Use paired two-sided t tests across seed vectors at family level 0.05 with Holm adjustment over the two tests. Claim a benefit over both only if both adjusted p values are at most 0.05 and both differences are negative.

For every interval, draw 10,000 samples of 240 whole seed indices with replacement using NumPy `default_rng(130240).integers(0,240,size=(10000,240))`. Use the same resamples across rules, rotations and spreads. Report pointwise 95% percentile intervals using linear interpolation. Report signs from the unrounded integer area totals. All individual spreads, controls, other outcomes and comparisons with shuffled labels are descriptive. Solve both strict inequalities in the compact weight on [0,1] using integer endpoint totals. This reports the sample interval of mixtures beating both baselines. It cannot establish superiority in a new population or over all fixed schedules.

## Checks

Compare delivery histories including absences through tick 48 over all rotations, using the fixed-slot permutation identity for each sender. Check 120 generated envelopes per run. At ideal fan-out there are 2,280 directed arrivals by tick 48. Only arrivals before tick 48 can change a decision. The specialized loop ends after movement at tick 47, so reconstruct receipt counts from emitted slots and audit them against the general kernel on the pilot. Keep all simulation outcomes, launch flags, offsets, test code, numerical summaries and a digest of this plan, the code and its simulator dependencies.
