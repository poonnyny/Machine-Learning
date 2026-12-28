import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "_code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from prepare_data import prepare_data
from train_knn import run_experiments
from plot_results import plot_flowchart, plot_results


def main():
    ## Run from any working directory; paths are based on this project.
    for folder in ["_result", "_evaluation", "_plot_result"]:
        (ROOT / folder).mkdir(exist_ok=True)
    df = prepare_data()
    results, tuning, distributions, matrices = run_experiments(df)
    plot_results(df, results, tuning, distributions, matrices)
    plot_flowchart()
    print("Finished. See _evaluation, _result and _plot_result.")


if __name__ == "__main__":
    main()