"""Ringkas hasil training dari log TensorBoard di results/<run-id>/MoveToTarget.
Pemakaian: python tools/summarize_runs.py MoveToTarget_Run01 NoStepPenalty_Run02
Juga menyimpan grafik cumulative reward ke results/reward_comparison.png (jika matplotlib ada).
"""
import sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parent.parent / "results"


def load(run):
    ea = EventAccumulator(str(ROOT / run / "MoveToTarget"))
    ea.Reload()
    return {t: [(e.step, e.value) for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}


def main(runs):
    data = {r: load(r) for r in runs}
    for r, s in data.items():
        rew = s["Environment/Cumulative Reward"]
        ln = s["Environment/Episode Length"]
        first_pos = next((st for st, v in rew if v > 0.8), None)
        print(f"\n== {r} ==")
        print(f"  reward awal  @ {rew[0][0]:>7}: {rew[0][1]:.3f}  | episode length {ln[0][1]:.1f}")
        print(f"  reward akhir @ {rew[-1][0]:>7}: {rew[-1][1]:.3f}  | episode length {ln[-1][1]:.1f}")
        print(f"  step pertama reward > 0.8: {first_pos}")
        for st, v in rew[:: max(1, len(rew) // 10)]:
            print(f"    {st:>7}  {v:+.3f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for r, s in data.items():
            ax[0].plot(*zip(*s["Environment/Cumulative Reward"]), label=r)
            ax[1].plot(*zip(*s["Environment/Episode Length"]), label=r)
        ax[0].set_title("Cumulative Reward"); ax[1].set_title("Episode Length (steps)")
        for a in ax:
            a.set_xlabel("training step"); a.grid(alpha=.3); a.legend()
        fig.tight_layout()
        out = ROOT / "reward_comparison.png"
        fig.savefig(out, dpi=120)
        print(f"\nGrafik: {out}")
    except ImportError:
        pass


if __name__ == "__main__":
    main(sys.argv[1:])
