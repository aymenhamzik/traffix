# TraffiX

**Smarter traffic lights for a simulated central Tunis, run by a team of cooperating agents.**

![The TraffiX live demo: a map of seven junctions with cars, buses, pedestrians and traffic lights](docs/demo.png)

TraffiX tests a simple question: do traffic lights that work together, and that look after pedestrians, buses and ambulances as well as cars, do better than ordinary signals?

In our simulations, cars waited **16% less** and pedestrians **29% less** than with actuated signals, the kind that react to sensors in the road. Everything runs in [SUMO](https://eclipse.dev/sumo/) on a simplified map with seven junctions. None of it was measured on real streets.

## Getting started

You need Python (we used 3.14). Clone the repository, open a terminal in its folder and run:

```
python -m pip install -r requirements.txt
python scripts/setup.py
python scripts/run_live.py
```

Then open http://localhost:8000, choose a scenario and an agent, and press Start. Trained models are included.

The demo shows the same traffic from seven points of view, including a pedestrian, a bus driver, an ambulance crew and a traffic operator. Alerts and explanations come in English, French and Arabic.

## How it works

```mermaid
flowchart TD
    N["8 network agents<br/>forecast, incidents, rain, rerouting..."] --> S["Supermaster<br/>watches the whole network"]
    S -- instructions --> M["Master<br/>one per junction, makes the decision"]
    J["5 junction agents<br/>traffic light, pedestrians,<br/>buses, emergency vehicles,<br/>sensor health"] -- suggestions --> M
    M --> R["Safety rules<br/>fixed, never learned"]
    R --> L["Traffic light"]
```

Only a junction's master can change its light. It puts safety first, then emergency vehicles, network instructions, buses, pedestrians and normal traffic.

The traffic light agent comes in three versions: max-pressure (the default), predictive, and reinforcement learning. Most other agents use XGBoost models. Three simpler jobs use a linear model or a small decision tree, because XGBoost was no better there.

A separate layer called Synapse explains decisions and writes alerts. It works offline with templates. To use a language model instead, set `ANTHROPIC_API_KEY` or `GROQ_API_KEY` before starting the demo. It can't control the lights.

## Results

We ran 7 controllers on 12 scenarios with 3 random seeds each. The models were trained on 2025 dates and the scenarios are set in 2026.

![Average wait for cars and pedestrians. TraffiX with max-pressure: 78.4 s and 16.0 s. Actuated signals: 93.4 s and 22.7 s. Fixed signals: 115.7 s and 31.3 s.](docs/results.png)

**What works.** TraffiX beats actuated signals in all 12 scenarios. In these runs it never gave a green while someone was still crossing. The fixed and actuated signals did so at least 800 times per run.

**What doesn't.**

- Coordinating the junctions brings no clear gain. Without the supermaster, cars wait about the same and pedestrians wait slightly less.
- The trained models hardly change waiting times compared with simple rules. They do stop false incident alarms, but they spot real incidents more slowly and missed 2 out of 6.
- The slowest car trips are still a little longer than with actuated signals.

Three seeds per scenario is not many, so don't read much into a single scenario. Results also depend on assumptions such as the traffic volumes and how drivers behave when a junction jams.

Every run is in `results/results.csv`, the statistical tests are in `results/significance.csv` and more charts are in `results/persona_charts.png`. Side experiments are in `results/benchmark/`.

## Commands

| Command | What it does |
|---|---|
| `python scripts/run_experiments.py` | Runs the experiments that aren't in `results/results.csv` yet. Ours are included, so add `--fresh` to redo them all (2-3 hours). |
| `python scripts/analyze.py` | Rebuilds the statistics and charts |
| `python scripts/train.py` | Retrains everything (up to an hour) and replaces the current models |
| `python scripts/benchmark.py models` | Compares algorithms. Other options: `tuning`, `synapse`, `tools`, `ablation`, `sweep`, `all` |
| `python -m pytest tests` | Runs the tests |
| `python scripts/check_architecture.py` | Checks that only the masters can change the lights |

For a quick try, run a single scenario and save it to its own file:

```
python scripts/run_experiments.py --scenario morning_peak --seeds 1 --out results/quick.csv
```

Don't run experiments and the live demo together on a computer with 8 GB of memory.

## Where things are

| Folder | Contents |
|---|---|
| `config/` | Settings and assumptions: scenarios, traffic volumes, calendar, safety rules |
| `traffix/` | The simulation, agents, training and web server |
| `frontend/` | The web app, already built. To edit it, run `npm install` and `npm run dev` there while the demo is running |
| `models/` | The trained models in use |
| `models_retrained/` | A newer set that did no better, kept for reference |
| `notebooks/` | A guided tour of the project in seven notebooks |
| `results/` | Experiment results and charts |

## Limits

- The map is simplified. `scripts/import_osm.py` can import the real streets.
- Traffic volumes and the effects of Ramadan, holidays and rush hour are our own estimates, set in `config/`.
- When the rain scenario floods a street, every controller gets congested and some trips never finish.
