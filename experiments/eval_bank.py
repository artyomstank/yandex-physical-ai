"""Evaluate one checkpoint on the base scene and on scene variants, in parallel.

Использует ту же функцию оценки, что и ``physical_ai.evaluate``, поэтому
результаты совпадают с официальной командой для тех же seed и параметров.

Проверка эксперта на банке аугментаций (этап 6) с отбором вариантов по порогу:

    python -m experiments.eval_bank --robot ur5e --task cup_plate --kind rl \
        --checkpoint runs/ppo/experts/ur5e/cup_plate/last.zip \
        --split train --episodes 50 --seed 50000 --workers 8 \
        --out runs/ur5e/cup_plate/robust/expert_train_bank \
        --min-success 0.8 --accepted-bank configs/scenes/train_accepted.json

Робастность BC (этап 5) на группе выбора и на отложенной группе:

    python -m experiments.eval_bank --robot ur5e --task cup_plate --kind bc \
        --checkpoint runs/ur5e/cup_plate/proprio/best.ts --split select \
        --episodes 50 --seed 50000 --out runs/ur5e/cup_plate/robust/proprio_select \
        --failure-videos 3
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path


def load_variants(scenes_dir, split=None, files=(), include_base=True):
    variants = [dict(name="base", types=[], parameters={})] if include_base else []
    if split:
        index = json.loads((Path(scenes_dir) / "index.json").read_text())
        for item in index["splits"][split]:
            params = json.loads((Path(scenes_dir) / item["file"]).read_text())
            variants.append(dict(name=item["name"], types=item["types"], parameters=params))
    for f in files:
        variants.append(dict(name=Path(f).stem, types=["custom"], parameters=json.loads(Path(f).read_text())))
    if not variants:
        raise ValueError("No scenes to evaluate")
    return variants


def _run_one(job):
    import torch

    torch.set_num_threads(1)
    from physical_ai.evaluate import checkpoint_policy, evaluate, save_result

    policy, observation, meta = checkpoint_policy(job["checkpoint"], job["kind"], job["robot"], job["task"])
    seeds = range(job["seed"], job["seed"] + job["episodes"])
    result = evaluate(job["robot"], job["task"], policy, observation, seeds, job["parameters"] or None, job["max_steps"])
    result.update(checkpoint=str(job["checkpoint"]), kind=job["kind"], checkpoint_sha256=meta["sha256"],
                  scene=job["name"], scene_types=job["types"])
    out = Path(job["out"]) / f"{job['name']}.json"
    save_result(result, out)
    failed = [row["seed"] for row in result["episodes"] if not row["success"]][: job["failure_videos"]]
    if failed:
        # Deterministic policy and seeded reset: re-running a seed reproduces the episode.
        policy, observation, _ = checkpoint_policy(job["checkpoint"], job["kind"], job["robot"], job["task"])
        evaluate(job["robot"], job["task"], policy, observation, failed, job["parameters"] or None,
                 job["max_steps"], video_dir=Path(job["out"]) / "videos" / job["name"])
    return dict(scene=job["name"], types="+".join(job["types"]) or "base", n=result["n"],
                successes=result["successes"], success_rate=result["success_rate"],
                wilson_low=result["wilson_95"][0], wilson_high=result["wilson_95"][1],
                failures=";".join(sorted({r["failure"] for r in result["episodes"] if not r["success"]})),
                video_seeds=" ".join(map(str, failed)))


def run(robot, task, kind, checkpoint, variants, out, episodes=50, seed=50000, max_steps=1000,
        workers=4, failure_videos=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(v, robot=robot, task=task, kind=kind, checkpoint=str(checkpoint), episodes=episodes,
                 seed=seed, max_steps=max_steps, out=str(out), failure_videos=failure_videos) for v in variants]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(_run_one, jobs))
    else:
        rows = [_run_one(job) for job in jobs]
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(dict(robot=robot, task=task, kind=kind, checkpoint=str(checkpoint),
                                                      episodes=episodes, seed=seed, rows=rows), indent=2))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--kind", choices=["rl", "bc"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scenes-dir", default="configs/scenes")
    p.add_argument("--split", choices=["train", "select", "test"])
    p.add_argument("--parameters", nargs="*", default=[], help="extra single-variant JSON files")
    p.add_argument("--no-base", action="store_true", help="skip the unmodified scene")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=50000)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--failure-videos", type=int, default=0, help="record up to N failed episodes per scene")
    p.add_argument("--min-success", type=float, help="threshold for --accepted-bank")
    p.add_argument("--accepted-bank", help="write variants with success_rate >= --min-success as a scene bank")
    a = p.parse_args()
    variants = load_variants(a.scenes_dir, a.split, a.parameters, include_base=not a.no_base)
    rows = run(a.robot, a.task, a.kind, a.checkpoint, variants, a.out, a.episodes, a.seed, a.max_steps,
               a.workers, a.failure_videos)
    for row in rows:
        print(f"{row['scene']:<24} {row['types']:<22} {row['successes']:>3}/{row['n']:<3} "
              f"SR={row['success_rate']:.2f}  [{row['wilson_low']:.2f}, {row['wilson_high']:.2f}]  {row['failures']}")
    if a.accepted_bank:
        if a.min_success is None:
            p.error("--accepted-bank requires --min-success")
        by_name = {v["name"]: v for v in variants}
        keep = [r["scene"] for r in rows if r["scene"] != "base" and r["success_rate"] >= a.min_success]
        drop = [r["scene"] for r in rows if r["scene"] != "base" and r["success_rate"] < a.min_success]
        Path(a.accepted_bank).write_text(json.dumps([by_name[n]["parameters"] for n in keep], indent=2))
        Path(a.accepted_bank).with_suffix(".names.json").write_text(json.dumps(dict(kept=keep, dropped=drop), indent=2))
        print(f"Accepted {len(keep)}/{len(keep) + len(drop)} variants -> {a.accepted_bank}; dropped: {drop}")


if __name__ == "__main__":
    main()
