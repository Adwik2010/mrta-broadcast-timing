# Proximity at launch

The [study plan](plan.md) tests whether a robot can choose its initial transmission phase from one local proximity observation. Run from the `research` directory with a fresh output directory.

```sh
python proximity/study.py main proximity/data
python proximity/study.py analyze proximity/data
```

The [stress test](../launch_stress) varies spread, observation noise and queueing.
