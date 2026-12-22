"""
Benchmarks for the report. Each one resumes if interrupted; outputs go to results/benchmark/.

  python scripts/benchmark.py models   [--quick]        algorithms per learned agent (minutes)
  python scripts/benchmark.py tuning   [--quick] [--apply]   tune each algorithm, default vs tuned (20-60 min)
  python scripts/benchmark.py ablation [--seeds 1 2]    one network agent switched off at a time
  python scripts/benchmark.py sweep    [--seeds 1 2]    demand levels, incl. the Webster baseline
  python scripts/benchmark.py synapse                   explainer questions in 3 languages
  python scripts/benchmark.py tools    [--quick]        tool registry, permissions, tool usage and orchestration time
  python scripts/benchmark.py charts                    redraw all tables and charts from saved results (seconds)
  python scripts/benchmark.py all

Optional, to include LightGBM in the comparison:  python -m pip install lightgbm
"""
import argparse

import _path  # noqa: F401
from traffix.evaluation import benchmark_models, benchmark_synapse, benchmark_system, benchmark_tools, benchmark_tuning

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["models", "tuning", "ablation", "sweep", "synapse", "tools", "charts", "all"])
    p.add_argument("--quick", action="store_true", help="models / tuning: fewer folds, rows and trials")
    p.add_argument("--apply", action="store_true", help="tuning: save the agents' best settings for the next training")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    p.add_argument("--scenario", nargs="+", default=benchmark_system.ABLATION_SCENARIOS)
    p.add_argument("--levels", nargs="+", type=int, default=[3000, 4000, 5000, 5500])
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.which == "charts":
        benchmark_models.redraw()
        benchmark_tuning.redraw()
        benchmark_system.redraw()
    if a.which in ("models", "all"):
        benchmark_models.run(a.quick)
    if a.which in ("tuning", "all"):
        benchmark_tuning.run(a.quick, a.apply)
    if a.which in ("tools", "all"):
        benchmark_tools.run(a.quick)
    if a.which in ("synapse", "all"):
        benchmark_synapse.run()
    if a.which in ("ablation", "all"):
        benchmark_system.ablation(a.seeds, a.scenario, a.workers)
    if a.which in ("sweep", "all"):
        benchmark_system.sweep(a.seeds, a.levels, workers=a.workers)
