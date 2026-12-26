# Launch sensing under continuous spread, noise and queueing

Recorded on 25 December 2026 UTC before evaluating the 192 new seeds. This exploratory study follows the equal-mixture result in the [launch experiment](../proximity/README.md). It tests whether its advantage survives a different distribution of starting positions and constrained transport. No optimization, retuning, formal tests or outcome-based stopping are planned. The local hash record has no independent registration date.

## Design

Use seeds 140000 through 140191. Generate 20 initial positions, 40 tasks, ranks and FIFO tie orders from the same independent keyed streams as `src.model.scenario` for uniform starts in the square of side 12√20. For each seed, draw one spread from the continuous uniform distribution on [0.12, 1] using NumPy `default_rng([seed,14]).uniform(.12,1.)`. Rescale the initial positions around the center by this fraction. Use the same exogenous draws across both channels, all schedules and all eight common rotations. Each seed supplies a single spread.

Keep anchored earliest-commitment reservations, horizon 48, period 8, unit-speed motion and the standard 1,024-byte model packets. Use the unchanged general simulator with a fixed offset per robot, replicated over all six frames. Add the common rotation modulo eight to every offset, including zeros. Use six schedules.

* **Gate** uses the existing ideal bit at launch. With at least two other robots at Euclidean distance at most 4, take floor(8 × rank / 20). Otherwise use zero.
* **Even** always takes the rank slot. **Sync** always takes zero.
* **Random** draws each fixed offset independently and uniformly from 0 through 7 with keyed stream 15.
* **Half** assigns the rank slot to a uniformly chosen subset of ten robot IDs, independent of ranks, selected by the first ten elements of a permutation from stream 16. All others use zero.
* **Noise** independently inverts each gate bit with probability 0.10, using a uniform draw below 0.10 from stream 17. The resulting offset stays fixed. There is no additional communication.

Compare ideal one-tick delivery with a work-conserving FIFO server that handles three broadcasts per tick with room for the whole mission. Use the same random within-tick ordering by frame across conditions. There are no erasures or overflows. Queued messages still pending at the horizon count as late. The FIFO channel may change realized delivery counts and packet ages. Keep all 18,432 runs and every outcome.

## Analysis

Average each outcome over eight rotations within seed and arm. Report means and gate minus each alternative on each channel. Negative differences favor the gate for waiting loss, travel and delay. Positive differences favor it for delivered counts and completion. Report 95% pointwise percentile intervals with linear interpolation from 10,000 paired whole-seed resamples using `default_rng(140192).integers(0,192,size=(10000,192))`. Use common resamples across channels, schedules and outcomes.

Waiting loss is the sum of capped service times divided by 1,920. Record team travel, completion, fixed offers, served and late broadcasts, delivered copies through tick 48, copies before tick 48, delivery fraction, and average receipt delay in ticks. Compute delay within a run over delivered copies, then average runs equally. A queued message that has yet to arrive contributes no latency observation. Report adverse and null comparisons alongside favorable outcomes.
