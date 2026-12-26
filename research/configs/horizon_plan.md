# Sensitivity to the mission cutoff

Exploratory, 25 December 2026. Prompted by questions after the simultaneous tie analysis. All original observations are known. This extension reuses the exact 240 replication seeds 60000–60239. It supplies no independent cases and no new significance tests. The mission deadline in the original comparison remains 48.

Run the unmodified reservation kernel on all anchor-choice depot and full-map endpoints, both schedules, eight rotations and exactly the same task layouts and phase ranks as the replication, for horizons 96 and 256. The program has no deadline-dependent decisions. These are longer versions of the same trajectories. Check the 48-tick prefix against the observed data and the 120-offer budget and verify 240 and 640 offers at the two longer horizons. Require nondecreasing accumulated waiting, visits and distance over time. Keep every input.

Report mean capped waiting differences in ticks per task, completion and travel at each horizon. Use bootstrap weights as in the replication, pairing by seed. If the 256-tick case includes unfinished tasks, retain censoring. Otherwise the final comparison also gives full observed mean waiting. Report a change of direction at any horizon. Compare travel within horizon only.

For an illustrative decision at tick 48, let one team distance unit cost lambda summed task-ticks. Divide the added total waiting by the distance saved to find the positive indifference value for the two sample-average policies in the dispersed layout. Use this value only when mean travel and waiting move in opposite directions. Calculate a pointwise bootstrap interval with the same paired weights and check the signs of bootstrap denominators. Do not treat it as an optimal policy or measured hardware cost.
