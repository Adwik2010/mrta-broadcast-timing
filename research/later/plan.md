# Does a delay require competing initial assignments?

**25 December 2026 · local prospective follow-up to an inspected subgroup.** A diagnostic on 192 exposed dispersed starts with lexicographic distance ties found 26 with distinct initial goals, including 18 where even spacing cost waiting. That observation motivates this test. It is outside the test sample. No external registration or timestamp is claimed.

## Design before evaluating the new sample

Use the matched 19 by 19 generator and reservation controller without modifying either. Screen sequential scenario keys from 5200000 in increasing order, taking the first 320 for which each robot at its dispersed start has a unique Manhattan-nearest task and the six nearest tasks are all different. Preserve every key and both design indicators. Sampling stops only on reaching the fixed count, with a hard failure at 100000 screened keys. All filtering is on pre-movement geometry, never outcomes. Retain incomplete missions. The sample is conditional on the geometry, and no inference to unrestricted starts is intended. The computational allocation chooses 320 paired scenarios as in the earlier main experiment. This is not a power guarantee.

A four-scenario functional pilot screened keys 5100000 to 5100066 with the same design. It recorded 96 missions and took approximately 0.11 seconds on one CPU. All communication and initial trajectory assertions passed. We inspected the counts, runtime and checks, without examining any pilot effect on service. The main range is disjoint.

Within each world compare synchronized and evenly spaced offsets under ideal one-tick delivery, for six rotations r. Use the same one sampled permutation of ranks on that world. Use the two following timings.

- Periodic uses r or rank plus r modulo six in each of four six-tick frames.
- Opening sends once per robot at tick zero, with all six claims received before the tick-one decision. In frames one to three use the same offsets as periodic. There is no further frame-zero transmission. This changes only timing. Both members of this comparison have the same packets, movements and decisions through the first six moves. New timing can first change decisions at tick seven. Later messages can include initial claims.

Each mission has 24 offered 1,406-byte broadcasts and 120 directed receipts. Check sender histories as multisets across rotations within each comparison. Mean communication frequency is matched over the 24 send ticks. Under Opening, the first inter-send gap can vary from six to eleven ticks. This is a controlled perturbation of the first frame. It is not a claim that all gaps remain periodic. Both comparisons measure waiting loss in percentage points, 100 times the area under the number of unfinished tasks divided by 310. The deadline is 31 moves for ten tasks. Service at or after the deadline contributes all 31 ticks.

## Analysis and falsification

One family of three planned two-sided paired t tests with Holm correction at 0.05. Compute the synchronized minus even difference in loss for Periodic, the corresponding difference for Opening, and Opening minus Periodic of those gaps. First average rotations within a scenario. Use one contrast per eligible seed and 10,000 paired whole-seed bootstrap draws, seed 5500000, for pointwise percentile 95% intervals on the three means. Report sample mean divided by sample SD of paired differences, positive, negative and tied counts and all three unadjusted and adjusted probabilities. No individual map, packet or rotation is a second independent unit.

A negative mean gap indicates delay under staggering. A loss in even a single correctly replayed Opening scenario would rule out simultaneous initial targeting or delayed receipt of initial claims as logically necessary for such a loss. Only infer an adverse mean if its estimate is negative and the corrected test rejects. A tie or a benefit is informative. Differences between timings describe interventions on the first sends and all their consequences, not mediation fractions. No external radio inference. No optional stopping, alternate hypotheses or outcome-dependent removals. Check all 7,680 retained missions with a separate implementation before relying on findings.
