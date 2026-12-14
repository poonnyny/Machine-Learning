# run_all.py
# Run full EEG clustering pipeline in sequence

import subprocess
import sys

SCRIPTS = [
    "load_data.py",
    "preprocess.py",
    "k_mean.py",
    "evaluation.py",
    "plot_result.py",
]

if __name__ == "__main__":
    for script in SCRIPTS:
        print(f"\n================ Running {script} ================")
        subprocess.run([sys.executable, script], check=True)
    print("\nAll steps completed successfully!")