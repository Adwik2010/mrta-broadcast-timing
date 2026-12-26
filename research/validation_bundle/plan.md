# ACBBA transfer plan

Recorded 25 December 2026 UTC after inspecting the upstream code and the earlier CBAA results, before any ACBBA simulation. This is a local exploratory plan without independent registration. The question is whether changing only packet slots changes unfinished area for a route-bundle allocator with ideal transport.

## Budget and design

- Use unmodified `ACBBAAllocator` and the scenario generator from CV MRTA Benchmark commit `6c7b7e5ac508a9a50cdd2938ca02c0da023c9e1e`. Target 120 new maps, 2,880 runs and two worker processes. Keep all maps and rotations. No effect-dependent stopping.
- Generate 120 maps in one call with seed 20261227. Each has ten known tasks and six robots in a 19 × 19 grid. Use upstream edge starts at x = 0 and y = 0, 4, 7, 11, 14 and 18. Also run the same maps with all robots at (0, 7). Both starts share the target exclusions of the edge generator.
- On map i, indexed from zero, assign offsets using `Random(840000 + i).sample(range(6), 6)`. Use every common rotation of these even offsets and of all-zero synchronous offsets for both starts. Deliver one padded 1,206-byte broadcast per sender in each six-tick frame to all five peers one tick later. Check directed counts and the exact per-sender multiset of age histories across rotations.
- Follow the CBAA grid timing. Process completion masks first and then all entries in sender-ID order, retaining emission order within each sender. Choose goals and build deltas every tick using upstream methods. Send buffered deltas and local completion bits before moving. Preserve bid counters and optional bundle metadata. Require exact packet round trips. Allow coincident point robots and take one step toward each goal, x before y. Any task entry counts as a visit. Run four full send frames plus one last move after all remaining packets arrive.

## Analysis

The primary contrast is even minus synchronous mean normalized unfinished area for each start. Count unfinished tasks before movement on ticks 0 through 24, sum and divide by 250. Negative values favor even offsets. Secondary outcomes are fraction complete after the last move, target entries after the first including simultaneous extras, and total team steps. Record excess simultaneous goal selections over distinct nonempty goals summed across ticks, plus auction entries transmitted before fan-out.

Average each schedule over all six rotations within a map and difference before averaging over the 120 map units. Report means, signed contrasts, counts by sign from integer totals, and pointwise 95% paired percentile intervals. Resample 120 whole map indices with replacement 20,000 times using Python `Random(20261228).choices` with shared index draws across starts and metrics. Linearly interpolate empirical quantiles at 0.025 and 0.975. Keep the two starts separate. Do not pool these maps with the CBAA campaign or infer differences between algorithms from unrelated map samples.
