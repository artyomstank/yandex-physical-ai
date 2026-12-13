"""Tables and plots for REPORT.md from run directories and evaluation JSONs.

    # кривые PPO по всей цепочке стадий; несколько прогонов — на одном графике
    python -m experiments.summarize ppo --target ur5e/cup_plate \
        --run base=runs/ppo --run lr1e-4=runs/ppo_lr1e-4 --out results/ppo_curves.png

    # кривые ошибки BC на train/val
    python -m experiments.summarize bc --run baseline=runs/ur5e/cup_plate/baseline \
        --run proprio=runs/ur5e/cup_plate/proprio --out results/bc_curves.png

    # таблица успешности из JSON оценок (Markdown + CSV)
    python -m experiments.summarize evals --eval RL=runs/ur5e/cup_plate/final/rl.json \
        --eval BC-proprio=runs/ur5e/cup_plate/final/proprio.json --out results/final_table

    # статистика датасета LeRobot
    python -m experiments.summarize dataset data/ur5e/cup_plate/train data/ur5e/cup_plate/val
"""

import argparse
import csv
import json
import math
from pathlib import Path

from physical_ai.rl import sha256


def labelled(items):
    out = []
    for item in items:
        label, sep, path = item.partition("=")
        out.append((label, path) if sep else (Path(item).name, item))
    return out


def stage_chain(run_dir, target):
    """Stage directories of the target chain in training order, from recipe_node.json."""
    run_dir = Path(run_dir)
    source = json.loads((run_dir / "outputs.json").read_text())[target]["source_stage"]
    chain, current = [], source
    while current:
        record = json.loads((run_dir / current / "recipe_node.json").read_text())
        chain.append(current)
        node = record["node"]
        current = node.get("resume_from") or node.get("transfer_from")
    return [run_dir / s for s in reversed(chain)]


def ppo_progress(run_dir, target):
    """Concatenate SB3 progress.csv of every stage; x = steps along the chain."""
    rows, offset, boundaries = [], 0, []
    for stage in stage_chain(run_dir, target):
        cfg = json.loads((stage / "config.json").read_text())
        rollout = cfg["n_steps"] * cfg["n_envs"]
        path = stage / "progress.csv"
        stage_rows = []
        if path.exists():
            with path.open() as f:
                stage_rows = [r for r in csv.DictReader(f) if r.get("rollout/ep_rew_mean")]
        if stage_rows:
            first = float(stage_rows[0]["time/total_timesteps"])
        for r in stage_rows:
            sr = r.get("rollout/success_rate")
            rows.append(dict(stage=stage.name,
                             step=offset + float(r["time/total_timesteps"]) - first + rollout,
                             ep_rew_mean=float(r["rollout/ep_rew_mean"]),
                             ep_len_mean=float(r.get("rollout/ep_len_mean") or "nan"),
                             success_rate=float(sr) if sr else float("nan")))
        # PPO завершает весь пакет шагов параллельных сред в конце стадии.
        offset += math.ceil(cfg["total_steps"] / rollout) * rollout
        boundaries.append((offset, stage.name))
    return rows, boundaries


def plot_ppo(runs, target, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [("ep_rew_mean", "Средняя награда"), ("success_rate", "Успех при обучении"),
            ("ep_len_mean", "Длина эпизода")]
    fig, axes = plt.subplots(len(keys), 1, figsize=(10, 9), sharex=True)
    table = []
    for label, run in runs:
        rows, boundaries = ppo_progress(run, target)
        x = [r["step"] for r in rows]
        for ax, (key, _) in zip(axes, keys):
            ax.plot(x, [r[key] for r in rows], label=label, lw=1.2)
        table += [dict(run=label, **r) for r in rows]
        for b, _ in boundaries:
            for ax in axes:
                ax.axvline(b, color="0.88", lw=0.5, zorder=0)
    for ax, (_, title) in zip(axes, keys):
        ax.set_ylabel(title)
    axes[-1].set_xlabel("Шаги среды по всем стадиям")
    axes[0].legend()
    axes[0].set_title(f"PPO · {target} · Серые линии отмечают границы стадий")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    write_csv(Path(out).with_suffix(".csv"), table)
    print(out)


def plot_bc(runs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    table = []
    for i, (label, run) in enumerate(runs):
        history = json.loads((Path(run) / "history.json").read_text())
        epochs = [h["epoch"] for h in history]
        color = f"C{i}"
        ax.plot(epochs, [h["train_mse"] for h in history], color=color, ls="--", label=f"{label} train")
        ax.plot(epochs, [h["val_mse"] for h in history], color=color, label=f"{label} val")
        best = min(history, key=lambda h: h["val_mse"])
        ax.scatter([best["epoch"]], [best["val_mse"]], color=color, zorder=3)
        table.append(dict(run=label, epochs=len(history), best_epoch=best["epoch"],
                          best_val_mse=best["val_mse"], train_mse_at_best=best["train_mse"],
                          final_train_mse=history[-1]["train_mse"], final_val_mse=history[-1]["val_mse"]))
    ax.set_yscale("log")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("MSE действий")
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    write_csv(Path(out).with_suffix(".csv"), table)
    print(markdown(table))


def eval_table(evals, out):
    rows = []
    for label, path in evals:
        r = json.loads(Path(path).read_text())
        seeds = [e["seed"] for e in r["episodes"]]
        failures = {}
        for e in r["episodes"]:
            if not e["success"]:
                failures[e["failure"]] = failures.get(e["failure"], 0) + 1
        rows.append(dict(model=label, kind=r.get("kind", ""), scene=r.get("scene", "base" if not r["parameters"] else "custom"),
                         n=r["n"], successes=r["successes"], success_rate=round(r["success_rate"], 3),
                         wilson_95=f"[{r['wilson_95'][0]:.2f}, {r['wilson_95'][1]:.2f}]",
                         seeds=f"{min(seeds)}-{max(seeds)}",
                         mean_steps=round(sum(e["steps"] for e in r["episodes"]) / r["n"], 1),
                         failures=", ".join(f"{k}:{v}" for k, v in sorted(failures.items())),
                         sha256=r.get("checkpoint_sha256", "")[:12]))
    write_csv(Path(out).with_suffix(".csv"), rows)
    Path(out).with_suffix(".md").write_text(markdown(rows) + "\n")
    print(markdown(rows))


def dataset_stats(dirs):
    rows = []
    for d in dirs:
        d = Path(d)
        meta = [json.loads(x) for x in (d / "meta/provenance.jsonl").read_text().splitlines() if x.strip()]
        manifest = json.loads((d / "manifest.json").read_text())
        attempts = manifest["attempts"]
        experts = sorted({m["expert_sha256"] for m in meta})
        rows.append(dict(dataset=str(d), episodes=len(meta), frames=sum(m["length"] for m in meta),
                         mean_len=round(sum(m["length"] for m in meta) / len(meta), 1),
                         attempts=len(attempts), successful_attempts=sum(a["success"] for a in attempts),
                         collection_success=round(sum(a["success"] for a in attempts) / len(attempts), 3),
                         seeds=f"{attempts[0]['seed']}-{attempts[-1]['seed']}",
                         scene_variants=len({json.dumps(m["parameters"], sort_keys=True) for m in meta}),
                         expert_sha256=", ".join(experts)))
    print(markdown(rows))
    return rows


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows):
    if not rows:
        return ""
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ppo")
    a.add_argument("--target", required=True)
    a.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    a.add_argument("--out", required=True)
    b = sub.add_parser("bc")
    b.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    b.add_argument("--out", required=True)
    c = sub.add_parser("evals")
    c.add_argument("--eval", action="append", required=True, metavar="LABEL=JSON")
    c.add_argument("--out", required=True, help="path stem for .md and .csv")
    d = sub.add_parser("dataset")
    d.add_argument("dirs", nargs="+")
    e = sub.add_parser("sha256")
    e.add_argument("files", nargs="+")
    args = p.parse_args()
    if args.cmd == "ppo":
        plot_ppo(labelled(args.run), args.target, args.out)
    elif args.cmd == "bc":
        plot_bc(labelled(args.run), args.out)
    elif args.cmd == "evals":
        eval_table(labelled(args.eval), args.out)
    elif args.cmd == "dataset":
        dataset_stats(args.dirs)
    else:
        for f in args.files:
            print(sha256(f), f)


if __name__ == "__main__":
    main()
