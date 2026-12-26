# Launch sensing under noise and queueing

The [study plan](plan.md) extends the [proximity experiment](../proximity) to intermediate starting widths and degraded sensing. Run from the `research` directory with a fresh output directory.

```sh
python launch_stress/stress.py main launch_stress/data
python launch_stress/stress.py analyze launch_stress/data
```

The [position control](../location_check) examines what a robot can infer from its own coordinates.
