# Reproducing the simulations

Install the [dependencies](../requirements.txt) from the repository root, then run `cd research`. Run all commands below from this directory. The examples use Python 3.12. Keep assertions enabled for verification. Each study can be run separately.

## Rebuild the overview figure

This follow-up tests five starting widths, two reservation rules, two schedules and eight rotations per scenario. A map is the unit of analysis. The plot shows the earliest-commitment rule, with effects computed as synchronized minus staggered. The whiskers are pointwise 95% paired bootstrap intervals.

```sh
python -c "from pathlib import Path; Path('results/raw').mkdir(parents=True, exist_ok=True); Path('results/processed').mkdir(parents=True, exist_ok=True)"
python -m experiments.follow --run results/raw/follow.csv.gz
python -m analysis.follow
python -m analysis.joint
python -m analysis.overview
```

The simulator checks 128 development cases before writing 38,400 rows. The analysis saves `results/processed/follow.csv`, `joint.csv` and `by_rotation.csv`. The last command writes `timing.png`. The raw writer requires a new file. To replot existing records, run only the analysis commands. See the [follow-up plan](configs_followup.md).

## Recreate the six-robot replay

```sh
python -m later.run main later/data
python -m later.analyze later/data later/processed
python author_work/case.py
```

Open `author_work/one_mission.html` locally. This [conditional experiment](later/plan.md) selects 320 scenarios where nearest targets are unique and distinct. It includes both opening conditions. The [quick demo](../demo.py) runs the common-opening subset with a separate implementation.

## Run the main study

For a single auction cell, run `python -m experiments.run --workers 2 --cell 1_depot_auction --dest replay/auction`. For the full [configuration](configs/main.json), use the commands below. The estimator verifies the complete set of cells. A single cell is sufficient to inspect the simulator output.

```sh
python -m experiments.run --workers 4
python -m analysis.estimate
```

The driver saves compressed results and a digest for each cell in `results/raw/main`. Estimates go to `results/processed`. See the [experiment plan](experiment_plan.md) for the original contrasts and decision rules.

## Other experiments

| Study | Entry point or design |
|:--|:--|
| Matched grid worlds | [Plan](matched/plan.md) · `python -m matched.run main matched/data/main --jobs 2` followed by `python -m matched.analyze matched/data/main matched/processed` |
| Benchmark adapters | [Collaborative visits](validation_cv/plan.md) · [Bundle auction](validation_bundle/plan.md) |
| Diagnostic studies | [Mechanism grid](mechanism_grid/plan.md) · [Census](census/plan.md) · [Boundary](boundary/plan.md) |
| Schedule comparisons | [Coupling certificates](couplings) · [Interactive tools](proof_lab) |
| Local scheduling | [Proximity](proximity) · [Launch stress](launch_stress) · [Position control](location_check) · [Retraining](location_retrain/plan.md) |

Run `python -m pytest` from the repository root for the self-contained test suite. Some additional validation and paper-building utilities expect the corresponding study outputs or manuscript files. The manuscript and large run archives are outside this code release.
