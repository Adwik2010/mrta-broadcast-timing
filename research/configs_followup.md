# Prospective check after the first five stages

25 December 2026. Triggered by a sign reversal observed in stage 2 and a three-robot example worked out after seeing it. The original five tests and sampling plan stay unchanged. This is a separate replication family. Before this freeze, no seeds at or above 60000 from src/model.py were inspected. The grid campaign uses a separate generator. No cutoff will be estimated or selected to maximize separation.

## Claim

With 20 robots, 40 tasks and period 8, a first-claim rule should benefit from staggering at a depot and incur greater restricted waiting under even spacing with dispersed starts. One explanation is that the winning claim can arrive before another reservation. A losing robot then diverts to a second task it does not yet know is taken. Alternately, even spacing could reduce travel while disrupting which robot gets which task. One result would not establish a unique mediation mechanism.

## Design

Use an independent reimplementation of first-claim reservation. Verify exact agreement in losses, duplicates and motion distances with the original at the two endpoints for all rotations of 4 development seeds (0 through 3) before the campaign. Extra diagnostic checks can use development seeds only. Uniform task maps, central start square with side fractions 0.12, 0.25, 0.50, 0.75 and 1, same seed and relative start positions across fractions. H = 48. Full service, one tick, every common rotation under sync and even. Match the generator, supports, envelope, timing and ID rules to the primary study. Use independent seeds 60000–60239. Separately stress-test selection by current position rather than last-service position when reassigned. Keep outcomes for every run. No exclusions.

A diversion is an immediate move from one pursued task to another at an allocation update after receiving a higher claim or completion. Count diversions toward a task physically under pursuit by another robot in the previous tick, with a still active incumbent at the start of the current tick, before processing new information. These are potential repeats. Count only tasks whose incumbent has actually arrived for a separate stale metric. Also record true duplicate assignment time, travel, completion and normalized unfinished area. These are observer measures only.

## Estimation

Repeat rotation averaging within each seed. D denotes sync minus even. Two new two-sided paired t tests of D in loss for the original reservation rule at side fractions .12 and 1. Apply Holm correction at family level .05 across these two tests. Require positive depot and negative uniform estimates and both corrected tests for a replicated reversal. Pointwise 95% bootstrap intervals use 10,000 common whole-seed multinomial resamples with RNG seed 9635. All intermediate spreads, diverted pursuits, completion, path metrics and current-position results are descriptive. If reversal disappears for the variant, limit its scope. The static first-report calculation and constructed examples only establish possibility.

## Integrity

Hash before runs. Do not edit the original plan or main engine. Document implementation failures before proceeding. A failed implementation check blocks the replication until corrected. No claim of independent external registration.

