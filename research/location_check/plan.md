# Can position alone explain the proximity result?

This is a local exploratory plan dated 25 December 2026, after [launch stress](../launch_stress/README.md) and before running the new comparisons. The checksums are local records with no external timestamp. The earlier centered launches might make absolute position a useful cue for spread. We will give the position control access to the map center and to past centered runs for tuning. We will examine both the original centered distribution and a shift in the location of the launch square.

## Simulation and controls

Use the setup and run functions of [launch stress](../launch_stress/stress.py). Each seed supplies one spread uniform on [0.12, 1], 20 uniform starts scaled around the map center by that spread, 40 fixed uniform tasks, independent ranks and common tie orders. The square world has halfwidth h = 6√20. Use the original centered positions as one condition. For the other, add a single two-dimensional shift to all starts with independent coordinates uniform on [−h(1−spread), h(1−spread)] from NumPy default_rng([seed,18]). This leaves the full launch square inside the map. Do not move the tasks. This manipulation preserves all peer distances and may also affect service geometry.

Use anchored reservations and fixed slots over six frames of eight ticks. Evaluate the same eight common rotations of every schedule, adding 0 through 7 to each slot modulo eight. Use one-tick ideal delivery and a FIFO server handling three broadcasts per tick. Each run offers 120 messages of 1,024 modeled bytes. Record all simulator outcomes.

* Even always assigns floor(8 × rank / 20).
* Gate assigns that slot if at least two other robots are within four Euclidean units at launch. Otherwise it assigns zero.
* Position uses the same choice when the larger absolute coordinate difference from the map center is at most q × h. Otherwise it assigns zero. At q = 0 define the schedule to be sync including at the exact center. At q = 1 it is even.

## Split and analysis

Run tests and a pilot on separate seeds 159996 through 159999 before the main simulation. The pilot uses q = 0.5 and exercises both placements and channels. Check the complete tuning grid in tests. Hash the plan, scripts, simulator sources and pilot records before fitting. Fit once on the 192 already exposed seeds 140000 through 140191 using centered ideal launches only. Evaluate q = 0, 0.1, …, 1 across all eight rotations. Minimize total integer waiting area across those runs. Break exact ties with the smaller q. Record all tuning results and the chosen q with hashes before evaluating the new seeds. Report explicitly if the solution is even or sync.

Use all 160 fresh seeds 160000 through 160159 for each placement, channel, schedule and rotation, with one globally frozen q. No retuning, stopping on outcomes or discarding runs. Average the eight rotations before inference. The primary descriptive outcome is normalized task waiting, the sum of capped service times divided by 1,920. Also report team travel, completion, delivery fraction and mean per-run packet delay. Report arm means, gate minus each control and position minus even. Negative differences favor the first schedule for waiting and distance. To compare placements, also estimate the translated minus centered change in each paired contrast on each channel. Use common 10,000 whole-seed paired bootstrap samples from NumPy default_rng(160160).integers(0,160,size=(10000,160)) with pointwise 2.5th and 97.5th percentiles by linear interpolation. These intervals condition on the selected control. There are no multiplicity corrections or confirmatory claims.

Verify the selection, rotation counts, geometry, queue accounting and numerical summaries independently. Check ideal outcomes against the separate reservation implementation. Retain adverse and uncertain comparisons.
