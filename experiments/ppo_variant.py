"""Derive a one-factor PPO recipe variant and reuse unchanged stages of a finished run.

Пример (этап 2, сравнение настроек PPO): в стадиях дообучения со SDE
(stage_012 и далее для ur5e/cup_plate) уменьшить learning_rate 2e-4 -> 1e-4,
а стадии 000-011 взять из уже обученного прогона runs/ppo без переобучения:

    python -m experiments.ppo_variant --recipe configs/ppo_calibrated.json \
        --target ur5e/cup_plate --from-stage stage_012 --set learning_rate=0.0001 \
        --out configs/ppo_lr1e-4.json --reuse-run runs/ppo --run-out runs/ppo_lr1e-4

Стадии до --from-stage остаются байт-в-байт такими же, поэтому
train_curriculum проверит и переиспользует скопированные last.zip
(отпечаток стадии включает узел рецепта и sha256 родителя).
"""

import argparse
import copy
import json
from pathlib import Path
import shutil

from physical_ai.train_curriculum import dependency_order

NUMERIC_KEYS = {
    "total_steps": int,
    "n_steps": int,
    "n_envs": int,
    "seed": int,
    "learning_rate": float,
    "ent_coef": float,
    "normal_fraction": float,
    "max_steps": int,
    "curriculum_phase": int,
}


def parse_assignment(text):
    key, sep, value = text.partition("=")
    if not sep or key not in NUMERIC_KEYS:
        raise ValueError(f"Expected KEY=VALUE with KEY in {sorted(NUMERIC_KEYS)}: {text}")
    return key, NUMERIC_KEYS[key](float(value))


def make_variant(recipe, target, from_stage, assignments=(), scales=()):
    """Return (new_recipe, changed_stage_ids). Only the target chain is kept."""
    chain = dependency_order(recipe, target)
    ids = [node["id"] for node in chain]
    if from_stage not in ids:
        raise ValueError(f"{from_stage} is not in the chain of {target}: {ids}")
    if not assignments and not scales:
        raise ValueError("Nothing to change: pass --set and/or --scale")
    changed = ids[ids.index(from_stage):]
    stages = []
    for node in chain:
        node = copy.deepcopy(node)
        if node["id"] in changed:
            for key, value in assignments:
                node["train"][key] = value
            for key, factor in scales:
                node["train"][key] = NUMERIC_KEYS[key](
                    round(node["train"][key] * factor)
                    if NUMERIC_KEYS[key] is int
                    else node["train"][key] * factor
                )
            # Reference hashes describe the original lineage, not this variant.
            node["reference_checkpoint_sha256"] = None
        stages.append(node)
    variant = dict(
        schema=1,
        description=(
            f"One-factor variant of {target}: from {from_stage} "
            f"set={dict(assignments)} scale={dict(scales)}"
        ),
        base_recipe_description=recipe.get("description"),
        changed_stages=changed,
        stages=stages,
        outputs={target: recipe["outputs"][target]},
    )
    return variant, changed


def prefill_run(variant, target, reuse_run, run_out):
    """Copy unchanged, already trained stages into the new run directory."""
    reuse_run, run_out = Path(reuse_run), Path(run_out)
    copied = []
    for node in dependency_order(variant, target):
        if node["id"] in variant["changed_stages"]:
            break
        source = reuse_run / node["id"]
        if not (source / "last.zip").exists() or not (source / "recipe_node.json").exists():
            raise FileNotFoundError(f"Base run lacks a finished stage: {source}")
        dest = run_out / node["id"]
        if dest.exists():
            continue
        shutil.copytree(source, dest)
        copied.append(node["id"])
    return copied


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recipe", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--from-stage", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--scale", action="append", default=[], metavar="KEY=FACTOR")
    p.add_argument("--out", required=True, help="new recipe JSON")
    p.add_argument("--reuse-run", help="finished run dir of the base recipe")
    p.add_argument("--run-out", help="run dir for the variant (needed with --reuse-run)")
    a = p.parse_args()
    recipe = json.loads(Path(a.recipe).read_text())
    assignments = [parse_assignment(x) for x in a.set]
    scales = [(k, float(v)) for k, v in (x.split("=", 1) for x in a.scale)]
    for key, _ in scales:
        if key not in NUMERIC_KEYS:
            raise ValueError(f"Cannot scale {key}")
    variant, changed = make_variant(recipe, a.target, a.from_stage, assignments, scales)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(variant, indent=2, ensure_ascii=False))
    print(f"Recipe: {a.out}; changed stages: {changed[0]}..{changed[-1]} ({len(changed)})")
    if a.reuse_run:
        if not a.run_out:
            p.error("--reuse-run requires --run-out")
        copied = prefill_run(variant, a.target, a.reuse_run, a.run_out)
        print(f"Reused {len(copied)} finished stages from {a.reuse_run} -> {a.run_out}")


if __name__ == "__main__":
    main()
