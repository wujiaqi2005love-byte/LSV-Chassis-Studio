"""Report availability of required / optional packages and write results/env_report.json."""
import importlib
import json
import platform
import sys
from pathlib import Path

REQUIRED = ["numpy", "scipy", "sklearn", "pandas", "matplotlib", "pyarrow", "yaml"]
OPTIONAL = ["torch", "xgboost", "lightgbm", "optuna", "pymoo", "botorch", "gpytorch",
            "SALib", "cma", "streamlit", "plotly"]


def probe(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "unknown")
    except Exception:
        return None


def main():
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "required": {n: probe(n) for n in REQUIRED},
        "optional": {n: probe(n) for n in OPTIONAL},
    }
    missing_req = [n for n, v in report["required"].items() if v is None]
    out = Path(__file__).resolve().parents[1] / "results" / "env_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if missing_req:
        print(f"\nMISSING REQUIRED: {missing_req}")
        sys.exit(1)


if __name__ == "__main__":
    main()
