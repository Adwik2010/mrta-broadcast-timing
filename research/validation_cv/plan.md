# Frozen exploratory transfer plan

Recorded on 25 December 2026 UTC after six pilot maps and before any main run. This local record has no independent registration or timestamp authority. The pilot used upstream generator seed 20261224 and offset seed 555 plus map index. I inspected outcomes pooled across schedules. Edge starts averaged 97.4% completion, depot starts 43.3%, and depot goals overlapped completely. Keep both settings and the original 25-tick horizon. Exclude all 144 pilot runs from inference. The pilot took about 1.7 seconds, making 500 new maps feasible.

## Fixed design

- Use the pinned allocator and generator in `upstream/`. Retain the pilot scheduler in `grid.py`, SHA-256 `b94a86481b5ae99fb50433a27c5886ad773df0d025758b6e969670aa24d4866b`.
- Generate 500 maps in one call with seed 20261225, 19 × 19 cells, six robots, ten known targets, and upstream edge-start exclusions. Run the same maps from the upstream edge positions and from a shared depot at (0, 7). These are paired starts on 500 maps.
- Map index i starts at zero. Draw one even-offset permutation with Python `Random(830000 + i).sample(range(6), 6)`. Reuse it for both starts. Compare all six common rotations of that permutation with all six common rotations of everyone at offset zero. Include every rotation and every map. This gives 12,000 runs.
- Deliver every fixed-length packet to all five peers after one tick. Broadcast once in each of four six-tick frames, then allow one last decision and move after the final delivery. Refresh local CBAA bids every tick. At a slot, send all unsent allocator deltas in generation order plus the local completion mask. Apply all incoming masks before processing payloads in sender order. Allow overlapping robots and move along x first. Verify delivery counts and the exact multisets of sender age histories across rotations, including initial absence.

## Estimates and uncertainty

The primary descriptive contrast is even minus synchronous normalized area under the unfinished fraction, reported separately for each start. Count unfinished tasks before each of 25 moves and divide the sum by 250. Negative values favor even timing. Secondary measures are completion fraction after the last move, extra target entries beyond the first including simultaneous visits, and total team cell steps. Also report excess simultaneous goal selections summed over ticks and per-run transmitted delta counts. These describe behavior and traffic content.

Average over rotations within each condition before differencing. Report the mean paired difference over maps, counts below, equal to and above zero, and pointwise 95% paired percentile intervals. Resample 500 whole map indices with replacement 20,000 times using Python `Random(20261226).choices`, with the same draws for every metric and start. Linearly interpolate empirical quantiles at 0.025 and 0.975. Retain exact integer totals for sign comparisons. No filtering, significance thresholds, pooling across starts or optional stopping. A degenerate interval describes the observed support and carries no general equivalence claim.
