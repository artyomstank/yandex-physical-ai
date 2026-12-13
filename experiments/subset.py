"""Whole-episode subset of a LeRobot train set for the data-volume ablation (stage 4).

Сборщик детерминирован: эксперт действует без шума, reset задаётся seed,
успешные эпизоды принимаются по порядку попыток. Поэтому повторный сбор
с тем же стартовым seed и меньшим ``--episodes`` даёт ровно первые K эпизодов
полного набора — целыми эпизодами и без перекодирования видео. После сбора
скрипт сверяет seeds, длины и контрольную сумму эксперта с полным набором.

    python -m experiments.subset --full data/ur5e/cup_plate/train --fraction 0.25 \
        --checkpoint runs/ppo/experts/ur5e/cup_plate/last.zip \
        --out data/ur5e/cup_plate/train_25
"""

import argparse
import json
import math
from pathlib import Path


def read_provenance(directory):
    lines = (Path(directory) / "meta/provenance.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def verify_prefix(full_dir, subset_dir):
    full, sub = read_provenance(full_dir), read_provenance(subset_dir)
    if not sub or len(sub) > len(full):
        raise ValueError(f"Subset has {len(sub)} episodes, full set has {len(full)}")
    for i, (a, b) in enumerate(zip(full, sub)):
        for key in ("robot", "task", "seed", "parameters", "length", "expert_sha256", "episode_index"):
            if a.get(key) != b.get(key):
                raise ValueError(f"Episode {i} differs in {key}: {a.get(key)!r} != {b.get(key)!r}")
    return dict(full_episodes=len(full), subset_episodes=len(sub),
                full_frames=sum(m["length"] for m in full), subset_frames=sum(m["length"] for m in sub),
                seeds=[m["seed"] for m in sub])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fraction", type=float, default=0.25)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    full_meta = read_provenance(a.full)
    manifest = json.loads((Path(a.full) / "manifest.json").read_text())
    k = max(1, math.ceil(len(full_meta) * a.fraction))
    if not a.verify_only:
        from physical_ai.data import collect

        first = full_meta[0]
        scene_bank = None
        if any(m["parameters"] for m in full_meta):
            raise ValueError("Subset re-collection supports the unmodified scene only")
        collect(first["robot"], first["task"], a.checkpoint, a.out, episodes=k,
                seed=manifest["attempts"][0]["seed"], max_attempts=len(manifest["attempts"]),
                scene_bank=scene_bank)
    report = verify_prefix(a.full, a.out)
    report["fraction"] = a.fraction
    (Path(a.out) / "subset_of.json").write_text(json.dumps(dict(report, full=str(a.full)), indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "seeds"}, indent=2))


if __name__ == "__main__":
    main()
