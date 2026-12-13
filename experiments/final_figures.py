"""Таблицы и графики для выбранной пары UR5e и cup_plate по журналам эксперимента."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.summarize import eval_table

P = Path("runs/ur5e/cup_plate")
R = Path("results/ur5e/cup_plate")
COLORS = ("#14618b", "#d96229")


def skills():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    for ax, folder, title in zip(axes, ["approach", ""], ["Подход к чашке", "Перенос и отпускание"]):
        for run, label, color in zip(["ppo_align", "ppo_short"], ["16 384", "8 192"], COLORS):
            with (Path("runs") / run / folder / "progress.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            ax.plot([int(r["time/total_timesteps"]) for r in rows],
                    [100 * float(r["rollout/success_rate"]) for r in rows], lw=2,
                    label=label + " шагов подхода", color=color, ls="--" if run == "ppo_short" else "-")
        ax.set_title(title)
        ax.set_xlabel("Шаги этой стадии")
        ax.grid(axis="y", alpha=.2)
        ax.set_ylim(-4, 104)
    axes[0].set_ylabel("Успех при обучении, %")
    axes[1].legend(loc="center", frameon=False, fontsize=9)
    fig.savefig(R / "skills.png", dpi=150)
    plt.close(fig)


def robustness():
    selection = json.loads((R / "selection.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, split, title, first in zip(axes, ["select", "test"], ["Выбор", "Итоговая проверка"],
                                        [selection["selection_seed"], selection["final_seed"]]):
        labels = ["Исходная", "Свет", "Стол", "Камера", "Физика"]
        variants = ["base"] + [split + "_" + v for v in selection["variants"]]
        table = []
        for j, (model, label) in enumerate([("proprio", "Проприоцепция"), ("aug_small", "С аугментациями")]):
            scores = []
            for v in variants:
                path = P / "robust" / f"{model}_{split}" / f"{v}.json"
                result = json.loads(path.read_text())
                params = {} if v == "base" else json.loads((Path("configs/scenes") / split / path.name).read_text())
                if (result["parameters"] != params or result["checkpoint_sha256"] != selection["models"][model]["sha256"]
                        or [r["seed"] for r in result["episodes"]] != list(range(first, first + 50))
                        or result["successes"] != sum(r["success"] for r in result["episodes"])):
                    raise ValueError(f"Расхождение параметров, модели или выборки: {path}")
                table.append((model, path))
                scores.append(100 * result["success_rate"])
            bars = ax.bar([i + (j - 0.5) * 0.4 for i in range(len(labels))], scores,
                          width=.37, color=COLORS[j], label=label)
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=9)
        eval_table(table, R / f"robust_{split}")
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_title(f"{title} · {first}–{first + 49}")
        ax.set_ylim(0, 115)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Доля успехов, %")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(R / "robustness.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    skills()
    robustness()
