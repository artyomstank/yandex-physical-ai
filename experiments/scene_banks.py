"""Generate scene-variant banks for robustness experiments (stages 5-6).

Четыре типа изменений сцены, каждый отдельно и в сочетаниях:

* ``light``   — яркость и направление основного источника света;
* ``table``   — цвет столешницы (нейтральные оттенки, не совпадающие с чашкой/тарелкой);
* ``camera``  — сдвиг камеры ``overview`` и угол обзора (видит только BC);
* ``physics`` — трение и масса чашки (меняет динамику, проверяется экспертом).

Варианты делятся на три непересекающиеся группы с разными seeds генератора:
``train`` (аугментации при сборе данных), ``select`` (выбор настроек),
``test`` (итоговая локальная проверка — для подбора не использовать).

    python -m experiments.scene_banks --robot ur5e --task cup_plate --out configs/scenes

Результат: ``configs/scenes/{train,select,test}.json`` — списки для
``physical_ai.data --scene-bank``; ``configs/scenes/<split>/<name>.json`` — отдельные
файлы для ``physical_ai.evaluate --parameters``; ``configs/scenes/index.json`` — описание.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from physical_ai.scenes import build_scene

TYPES = ("light", "table", "camera", "physics")
SPLIT_SEEDS = {"train": 101, "select": 202, "test": 303}

# Defaults from physical_ai/scenes.py.
LIGHT_DIFFUSE = 0.85
LIGHT_DIR = np.array([0.2, 0.3, -1.0])
TABLE_RGBA = np.array([0.62, 0.58, 0.50, 1.0])
CAMERA_POS = np.array([1.25, -1.15, 1.35])
CAMERA_FOVY = 48.0
CUP_FRICTION = 1.2
CUP_BOTTOM_MASS = 0.03

# Bounded ranges: the expert sees exact state, so visual changes cannot hurt it,
# while physics ranges stay mild enough for the expert to keep >= 80% success.
RANGES = dict(
    light_scale=(0.55, 1.15),
    light_dir_jitter=0.35,
    table_jitter=0.14,
    camera_shift=0.06,
    camera_fovy=(43.0, 54.0),
    cup_friction=(0.8, 1.6),
    cup_mass_scale=(0.7, 2.0),
)


def cup_geoms(task):
    names = []
    for i in range(2 if task == "cup_distractor" else 1):
        names += [f"cup{i}_bottom", f"cup{i}_lid"]
        names += [f"cup{i}_wall{j}" for j in range(12)]
        names += [f"cup{i}_handle{j}" for j in range(3)]
    return names


def r3(x):
    return [round(float(v), 4) for v in np.atleast_1d(x)]


def sample_change(kind, rng, task):
    if kind == "light":
        scale = rng.uniform(*RANGES["light_scale"])
        direction = LIGHT_DIR + rng.uniform(-1, 1, 3) * RANGES["light_dir_jitter"] * [1, 1, 0]
        return {"light": {"key_light": {"diffuse": r3([LIGHT_DIFFUSE * scale] * 3), "dir": r3(direction)}}}
    if kind == "table":
        rgb = np.clip(TABLE_RGBA[:3] + rng.uniform(-1, 1) * RANGES["table_jitter"]
                      + rng.uniform(-0.05, 0.05, 3), 0.15, 0.9)
        return {"geom": {"table_top": {"rgba": r3([*rgb, 1.0])}}}
    if kind == "camera":
        pos = CAMERA_POS + rng.uniform(-1, 1, 3) * RANGES["camera_shift"]
        return {"camera": {"overview": {"pos": r3(pos), "fovy": r3(rng.uniform(*RANGES["camera_fovy"]))}}}
    if kind == "physics":
        friction = rng.uniform(*RANGES["cup_friction"])
        mass_scale = rng.uniform(*RANGES["cup_mass_scale"])
        geoms = {name: {"friction": r3([friction, 0.01, 0.001])} for name in cup_geoms(task)}
        for name in geoms:
            if name.endswith("_bottom"):
                geoms[name]["mass"] = r3(CUP_BOTTOM_MASS * mass_scale)
        return {"geom": geoms}
    raise ValueError(f"Unknown change type: {kind}")


def merge(*changes):
    out = {}
    for change in changes:
        for section, entries in change.items():
            for name, attrs in entries.items():
                out.setdefault(section, {}).setdefault(name, {}).update(attrs)
    return out


def make_split(split, robot, task, per_type, combos, types=TYPES):
    rng = np.random.default_rng(SPLIT_SEEDS[split])
    variants = []
    for kind in types:
        for i in range(per_type):
            variants.append(dict(name=f"{split}_{kind}_{i}", types=[kind],
                                 parameters=sample_change(kind, rng, task)))
    for i in range(combos):
        kinds = sorted(rng.choice(types, size=min(2 + i % 2, len(types)), replace=False).tolist())
        variants.append(dict(name=f"{split}_combo_{i}", types=kinds,
                             parameters=merge(*(sample_change(k, rng, task) for k in kinds))))
    for v in variants:
        build_scene(robot, task, v["parameters"])  # raises on unknown names/attributes
    return variants


def write_banks(out, robot, task, sizes, types=TYPES):
    out = Path(out)
    index = dict(schema=1, robot=robot, task=task, ranges=RANGES, split_seeds=SPLIT_SEEDS, splits={})
    for split, (per_type, combos) in sizes.items():
        variants = make_split(split, robot, task, per_type, combos, types)
        (out / split).mkdir(parents=True, exist_ok=True)
        for v in variants:
            (out / split / f"{v['name']}.json").write_text(json.dumps(v["parameters"], indent=2))
        (out / f"{split}.json").write_text(json.dumps([v["parameters"] for v in variants], indent=2))
        index["splits"][split] = [dict(name=v["name"], types=v["types"],
                                       file=f"{split}/{v['name']}.json") for v in variants]
    (out / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False))
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default="ur5e")
    p.add_argument("--task", default="cup_plate")
    p.add_argument("--out", default="configs/scenes")
    p.add_argument("--train", type=int, nargs=2, default=[4, 4], metavar=("PER_TYPE", "COMBOS"))
    p.add_argument("--select", type=int, nargs=2, default=[2, 2], metavar=("PER_TYPE", "COMBOS"))
    p.add_argument("--test", type=int, nargs=2, default=[2, 3], metavar=("PER_TYPE", "COMBOS"))
    a = p.parse_args()
    index = write_banks(a.out, a.robot, a.task, dict(train=a.train, select=a.select, test=a.test))
    for split, items in index["splits"].items():
        print(f"{split}: {len(items)} variants -> {Path(a.out) / (split + '.json')}")


if __name__ == "__main__":
    main()
