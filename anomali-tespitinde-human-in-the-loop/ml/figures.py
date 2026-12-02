from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from demo import pick_most_uncertain, run_scenario, simulate_expert
from generator import generate_sessions
from models import predict_lightgbm, score_isolation_forest, train_isolation_forest, train_lightgbm

OUT = Path(__file__).resolve().parent.parent / "docs" / "images" / "charts"
GROUPS = [("normal", "Normal", "#2a78d6"), ("new_normal", "Kripto (yeni normal)", "#eb6834"), ("anomaly", "Gerçek saldırı", "#1baf7a")]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
})


def score_distribution(test: pd.DataFrame, threshold: float) -> None:
    """Small multiples of Isolation Forest scores per group after the shift, with the alert threshold marked."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    bins = np.linspace(test.if_score.min(), test.if_score.max(), 50)
    for ax, (key, label, color) in zip(axes, GROUPS):
        values = test.loc[test.ground_truth == key, "if_score"]
        ax.hist(values, bins=bins, color=color, edgecolor=SURFACE, linewidth=1)
        ax.axvline(threshold, color=INK, linewidth=1.5, linestyle="--")
        ax.set_title(f"{label}  ·  alarm oranı %{(values > threshold).mean() * 100:.0f}", loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].annotate("alarm eşiği", xy=(threshold, 1), xycoords=("data", "axes fraction"), xytext=(6, -12),
                     textcoords="offset points", color=INK, fontsize=10)
    axes[-1].set_xlabel("Isolation Forest anomali skoru (sağa doğru daha sıra dışı)")
    fig.suptitle("Kripto lansmanı sonrası: Isolation Forest skor dağılımı", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "01-if-score-distribution.png", dpi=160)


def confusion_matrices(test: pd.DataFrame, lgbm) -> None:
    """Side-by-side alarm matrices (ground truth x decision) before and after HITL."""
    before = test.if_flag.to_numpy()
    after = before.copy()
    after[after] = predict_lightgbm(lgbm, test[test.if_flag]) >= 0.5
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, alarm, title in zip(axes, [before, after], ["HITL öncesi\nsadece Isolation Forest", "HITL sonrası\nIsolation Forest + LightGBM"]):
        matrix = np.array([[((test.ground_truth == k).to_numpy() & a).sum() for a in (alarm, ~alarm)] for k, _, _ in GROUPS])
        share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f0efec", "#2a78d6", "#104281"]), vmin=0, vmax=1)
        for (i, j), n in np.ndenumerate(matrix):
            ax.text(j, i, f"{n}\n%{share[i, j] * 100:.0f}", ha="center", va="center", fontsize=11, color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], ["Alarm", "Alarm yok"])
        ax.set_yticks([0, 1, 2], [g[1] for g in GROUPS])
        ax.set_title(title, fontsize=11, loc="left")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Uzmanın önüne düşen alarmlar (2000 yeni oturum)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "02-confusion-before-after.png", dpi=160)


def rounds_chart(seeds: int = 10) -> None:
    """Crypto alarm rate and attack recall across HITL rounds, averaged over several seeds."""
    table = pd.concat([run_scenario(seed) for seed in range(seeds)]).groupby("stage", sort=False).mean().iloc[1:]
    labels = ["HITL\nöncesi"] + [f"{i}. tur\n({n} etiket)" for i, n in enumerate([30, 50, 70, 90], start=1)]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    series = [("crypto_alarm_rate", "Kripto oturumlarına alarm", "#eb6834", -16), ("anomaly_recall", "Yakalanan gerçek saldırı", "#1baf7a", 8)]
    for column, name, color, offset in series:
        values = table[column].to_numpy() * 100
        ax.plot(x, values, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=name)
        ax.annotate(f"%{values[0]:.1f}", (x[0], values[0]), textcoords="offset points", xytext=(12, offset), color=INK, fontsize=10)
        ax.annotate(f"{name}  %{values[-1]:.1f}", (x[-1], values[-1]), textcoords="offset points", xytext=(-8, 10), ha="right", color=INK, fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylim(-5, 110)
    ax.set_ylabel("Oran (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="center right", frameon=False)
    ax.set_title(f"HITL turları boyunca alarm oranları ({seeds} tekrar ortalaması)", loc="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "03-hitl-rounds.png", dpi=160)


def main() -> None:
    """Reproduces the single-seed scenario used by the figures and writes all PNGs to docs/images."""
    OUT.mkdir(parents=True, exist_ok=True)
    iforest = train_isolation_forest(generate_sessions(3000, "initial", seed=7))
    baseline = score_isolation_forest(iforest, generate_sessions(200, "initial", seed=50))
    shifted = score_isolation_forest(iforest, generate_sessions(1000, "shift", seed=100))
    test = score_isolation_forest(iforest, generate_sessions(2000, "shift", seed=200))

    labeled = simulate_expert(baseline[baseline.if_flag])
    pool = shifted[shifted.if_flag].sample(frac=1, random_state=0)
    lgbm = None
    for _ in range(3):
        picked = pick_most_uncertain(pool, lgbm, 20)
        labeled = pd.concat([labeled, simulate_expert(picked)])
        pool = pool.drop(picked.index)
        lgbm = train_lightgbm(labeled)

    score_distribution(test, threshold=0.0)
    confusion_matrices(test, lgbm)
    rounds_chart()
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
