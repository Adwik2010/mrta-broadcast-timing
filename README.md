# Broadcast timing in multi-robot task allocation

Can a robot team travel less and still keep tasks waiting longer? In these simulations, **yes**. With 20 robots starting across the map, staggering broadcasts shortened travel and increased waiting on **209 of 240** paired maps. Starting the team near a common depot reversed the average effect on waiting.

![Staggering saved travel at all five starting widths. Its effect on task waiting changed direction as robots started farther apart.](docs/timing.png)

## Replay one mission

With Python 3.12 installed, run these commands from a terminal. The demo uses only the standard library.

```sh
git clone https://github.com/Adwik2010/mrta-broadcast-timing.git
cd mrta-broadcast-timing
python demo.py
```

Six robots start with distinct targets and make the same first broadcast. Every run has **24 broadcasts and 120 receipts**. The table shifts the schedule through six clock offsets. In rotation 3, one visit slips from tick 13 to tick 18. The other nine first visits stay the same.

- Open [docs/mission.html](docs/mission.html) in a browser from your local copy to step through that rotation.
- Run `python demo.py --all` to compare 320 maps with distinct opening targets. Across the six rotations per map, staggering improved waiting on 57 maps, tied on 148 and increased waiting on 115.

## Compare five schedules

Use a fresh Python 3.12 environment for the full simulator. The first run compiles the simulation kernel.

```sh
python -m pip install -r requirements.txt
python research/compare.py
python -m pytest
```

The comparison uses matched maps and cycles through every clock offset. To reproduce the two endpoints in the figure, run `python research/compare.py --count 240 --schedules sync even`.

| Starting region | Waiting · synchronized | Waiting · staggered | Travel · synchronized | Travel · staggered |
|:--|--:|--:|--:|--:|
| Central 12% of map width | 67.20% | 56.24% | 925.04 | 769.46 |
| Full map | 26.00% | 27.20% | 573.13 | 460.95 |

Waiting is the average fraction of tasks still open over 48 ticks. Unfinished tasks count through the deadline. Travel is total team distance in simulation units. Each mission has 40 tasks, 120 broadcasts and 2,280 successful receipts. These results apply to earliest-commitment reservations with ideal communication. Changing the allocation rule or the channel changes the comparison.

## Explore the code

| Start here | What you can change or inspect |
|:--|:--|
| [Comparison tool](research/compare.py) | Team size, task density, allocation rule, loss, persistence and schedules. Run `python research/compare.py --help` for the options. |
| [Simulator](research/src/model.py) | Local decisions, message delivery, robot motion and metrics |
| [Experiments](research/experiments) and [analysis](research/analysis) | Paired scenario generation, uncertainty estimates and plots |
| [Grid model](research/matched) and [independent replay](research/later/independent.py) | The six-robot example and checks on its timing |

[Reproduce the studies](research/README.md) · [Code provenance and third-party licenses](docs/provenance.md)
