"""Full training run with isolated outputs."""

from pathlib import Path
import tempfile, json, platform
from importlib.metadata import version
from secom_experiments import ROOT
from validation import run_comparison, run_search
from final_evaluation import freeze, evaluate


def reproduce():
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="secom_", dir=runs))
    libs = [
        "scikit-learn",
        "numpy",
        "pandas",
        "scipy",
        "torch",
        "pytorch-tabnet",
        "xgboost",
        "lightgbm",
        "catboost",
        "threadpoolctl",
    ]
    packages = {name: version(name) for name in libs}
    packages["python"] = platform.python_version()
    (dest / "environment.json").write_text(json.dumps(packages, indent=2))
    run_comparison(dest / "comparison")
    run_search(dest / "validation")
    freeze(dest / "test", dest / "validation")
    print(evaluate(dest / "test").round(4).to_string(index=False))
    print(dest.relative_to(ROOT))


if __name__ == "__main__":
    reproduce()
