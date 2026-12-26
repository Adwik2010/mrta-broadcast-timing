# Arrival-based tie sensitivity

25 December 2026. This exploratory test responds to a technical concern raised after inspection of the main, replication and diagnostic comparisons. The confirmatory results remain fixed. The key question is whether a dispersed delay under even offsets persists when directly breaking same-tick reservation ties by a robot's predicted arrival. This differs from allowing a lower-priority robot to continue in parallel. It tests a rule a designer could actually implement.

## Design fixed before evaluation

Use 240 new seeds 80000–80239 that have not entered any analysis. Repeat the last-service choice reservation comparison for central 12% and full starts from the same generator. Use 20 robots, 40 tasks, horizon 48, period 8, sync and even, ideal transport and all eight rotations. Each robot sends six padded 1,024-byte packets as before.

For each input run three rules. Preserve the earlier commitment regardless of distance. Among equal ticks, compare the original lower ID rule to earlier predicted arrival then lower ID. Also use arrival only at tick zero, with ID ties thereafter. The latter separates initial competition from all later same-tick claims. Compute the integer arrival estimate when a robot commits, as its current tick plus the larger of one and the ceiling of distance from current position. Preserve it until release or completion. Every packet can carry the estimate even when the receiver ignores it. No predictions or decisions use the task observer.

## Checks and failure conditions

The three rules must coincide on the shared and separated three-robot construction at period eight, where simultaneous competitors tie on arrival. Test the priority ordering separately for three kinds of ties and a later fast robot. Run the unchanged rule against the earlier reservation simulator at every input. Require all fields to agree within 1e-8, and require every packet count. Retain every scheduled input. Correct and record technical failures before interpretation.

## Interpretation

Average over rotations within schedule and seed. Use whole-seed paired percentile bootstrap intervals with 10,000 resamples, seed 8117. Report the loss gap (sync minus even), its change from the ID comparison and all component means. Give travel, completion, excess pursuit and counts of simultaneously shorter travel and longer waits. No new significance test. If dispersed mean loss no longer favors synchrony under arrival ties, explicitly restrict the empirical reversal to the original tie policy and report the change. A reversal under both types of tie rule would weaken the claim that arbitrary ID priority alone is necessary. The difference does not identify the proportion causally attributable to any one trajectory mechanism.
