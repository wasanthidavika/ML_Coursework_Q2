"""
End-to-end pipeline runner.

Run the whole assignment pipeline in order:
    python3 main.py

Or run any stage individually from inside src/ (each script is also
independently runnable), e.g.:
    cd src && python3 data_loader.py
    cd src && python3 eda_preprocessing.py
    cd src/models && python3 arima_model.py
    cd src/models && python3 ml_model.py
    cd src/models && python3 dl_model.py
    cd src/models && python3 garch_model.py
    cd src && python3 evaluate_compare.py
"""

import subprocess
import sys
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")

STAGES = [
    ("1. Dataset understanding",              [sys.executable, "data_loader.py"], SRC),
    ("2. EDA & preprocessing",                [sys.executable, "eda_preprocessing.py"], SRC),
    ("3a. SARIMA model",                      [sys.executable, "arima_model.py"], os.path.join(SRC, "models")),
    ("3b. Random Forest / XGBoost models",    [sys.executable, "ml_model.py"], os.path.join(SRC, "models")),
    ("3c. GRU deep learning model",           [sys.executable, "dl_model.py"], os.path.join(SRC, "models")),
    ("4. GARCH volatility model",             [sys.executable, "garch_model.py"], os.path.join(SRC, "models")),
    ("5. Model comparison & reflection",      [sys.executable, "evaluate_compare.py"], SRC),
]


def main():
    for title, cmd, cwd in STAGES:
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)
        result = subprocess.run(cmd, cwd=cwd)
        if result.returncode != 0:
            print(f"Stage failed: {title}")
            sys.exit(result.returncode)
    print("\nPipeline complete. See results/figures, results/metrics and docs/ for outputs.")


if __name__ == "__main__":
    main()
