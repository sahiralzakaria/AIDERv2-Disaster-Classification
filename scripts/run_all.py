"""Train and evaluate every configuration with every seed. Safe to restart: finished work is skipped.

Usage:  python scripts/run_all.py              (all configs, seeds 0 1 2)
        python scripts/run_all.py --seeds 0    (one seed first)
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["baseline", "degradation", "eca", "baseline_official"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    args = ap.parse_args()
    for seed in args.seeds:
        for name in args.configs:
            run = ROOT / "outputs" / "runs" / name / f"seed{seed}"
            if not (run / "done").exists():
                cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config",
                       str(ROOT / "configs" / f"{name}.json"), "--seed", str(seed)]
                if (run / "last.pt").exists():
                    cmd.append("--resume")
                subprocess.run(cmd, check=True)
            if not (run / "test" / "summary.json").exists():
                subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--run", str(run)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "summarize.py")], check=True)


if __name__ == "__main__":
    main()
