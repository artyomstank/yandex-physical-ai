"""Fast checks of the experiment helpers; no training or rendering."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def calibrated():
    return json.loads((ROOT / "configs/ppo_calibrated.json").read_text())


def test_ppo_variant_changes_only_suffix_and_keeps_prefix_identical():
    from experiments.ppo_variant import make_variant
    from physical_ai.train_curriculum import dependency_order

    recipe = calibrated()
    variant, changed = make_variant(recipe, "ur5e/cup_plate", "stage_012", [("learning_rate", 1e-4)])
    base = {n["id"]: n for n in dependency_order(recipe, "ur5e/cup_plate")}
    chain = dependency_order(variant, "ur5e/cup_plate")
    assert [n["id"] for n in chain] == list(base)
    assert changed[0] == "stage_012" and changed[-1] == recipe["outputs"]["ur5e/cup_plate"]
    for node in chain:
        if node["id"] in changed:
            assert node["train"]["learning_rate"] == 1e-4
        else:
            # identical node -> identical train_curriculum fingerprint -> safe reuse
            assert node == base[node["id"]]


def test_ppo_variant_scale_and_errors():
    from experiments.ppo_variant import make_variant, parse_assignment

    variant, changed = make_variant(calibrated(), "ur5e/cup_plate", "stage_020", scales=[("total_steps", 0.5)])
    last = {n["id"]: n for n in variant["stages"]}[changed[-1]]
    assert last["train"]["total_steps"] == 30000
    with pytest.raises(ValueError):
        make_variant(calibrated(), "ur5e/cup_plate", "stage_999", [("seed", 1)])
    with pytest.raises(ValueError):
        parse_assignment("policy=big")


def test_prefill_copies_only_unchanged_stages(tmp_path):
    from experiments.ppo_variant import make_variant, prefill_run

    variant, changed = make_variant(calibrated(), "ur5e/cup_plate", "stage_002", [("ent_coef", 0.001)])
    for sid in ["stage_000", "stage_001", "stage_002"]:
        (tmp_path / "base" / sid).mkdir(parents=True)
        (tmp_path / "base" / sid / "last.zip").write_bytes(b"x")
        (tmp_path / "base" / sid / "recipe_node.json").write_text("{}")
    copied = prefill_run(variant, "ur5e/cup_plate", tmp_path / "base", tmp_path / "new")
    assert copied == ["stage_000", "stage_001"]
    assert not (tmp_path / "new" / "stage_002").exists()


def test_scene_banks_are_valid_disjoint_and_cover_types(tmp_path):
    from experiments.scene_banks import TYPES, write_banks
    from physical_ai.scenes import build_scene

    index = write_banks(tmp_path, "ur5e", "cup_plate", dict(train=[2, 2], select=[1, 1], test=[1, 2]))
    seen = {}
    for split, items in index["splits"].items():
        bank = json.loads((tmp_path / f"{split}.json").read_text())
        assert len(bank) == len(items)
        assert {t for item in items for t in item["types"]} >= set(TYPES)
        for params in bank:
            build_scene("ur5e", "cup_plate", params)
            key = json.dumps(params, sort_keys=True)
            assert key not in seen, f"variant shared by {seen.get(key)} and {split}"
            seen[key] = split


def test_subset_prefix_check(tmp_path):
    from experiments.subset import verify_prefix

    def write(name, seeds):
        d = tmp_path / name / "meta"
        d.mkdir(parents=True)
        rows = [dict(robot="ur5e", task="cup_plate", seed=s, parameters={}, length=10 + i,
                     expert_sha256="e", episode_index=i) for i, s in enumerate(seeds)]
        (d / "provenance.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    write("full", [1000, 1002, 1003, 1005])
    write("ok", [1000])
    write("bad", [1002])
    assert verify_prefix(tmp_path / "full", tmp_path / "ok")["subset_frames"] == 10
    with pytest.raises(ValueError, match="seed"):
        verify_prefix(tmp_path / "full", tmp_path / "bad")


def test_submission_file_checks(tmp_path):
    from experiments.submission import check
    from physical_ai.rl import sha256

    entry = dict(robot="ur5e", task="cup_plate")
    for key, folder, name in [("rl", "rl", "last.zip"), ("bc_baseline", "baseline", "best.ts"),
                              ("bc_proprio", "proprio", "best.ts"), ("bc_robust", "robust", "best.ts")]:
        path = tmp_path / "artifacts/ur5e/cup_plate" / folder / name
        path.parent.mkdir(parents=True)
        path.write_bytes(key.encode())
        path.with_suffix(".json").write_text(json.dumps(dict(robot="ur5e", task="cup_plate", sha256=sha256(path))))
        entry[key] = str(path.relative_to(tmp_path))
    (tmp_path / "REPORT.md").write_text("# report")
    (tmp_path / "submission.json").write_text(json.dumps(dict(schema=1, report="REPORT.md", models=[entry])))
    meta = tmp_path / "data/ur5e/cup_plate/train/meta"
    meta.mkdir(parents=True)
    rl_sha = sha256(tmp_path / entry["rl"])
    (meta / "provenance.jsonl").write_text(json.dumps(dict(expert_sha256=rl_sha)))
    problems, _ = check(tmp_path, run_models=False)
    assert problems == []
    from physical_ai.reset_states import bank_digest

    checksums = {meta.parent.relative_to(tmp_path).as_posix(): bank_digest(meta.parent)}
    (tmp_path / "datasets.sha256.json").write_text(json.dumps(checksums))
    assert check(tmp_path, run_models=False)[0] == []
    (meta / "provenance.jsonl").write_text(json.dumps(dict(expert_sha256="other")))
    (tmp_path / entry["bc_robust"]).with_suffix(".json").unlink()
    problems, _ = check(tmp_path, run_models=False)
    assert any("expert_sha256" in p for p in problems)
    assert any("sidecar" in p for p in problems)
    assert any("контрольная сумма данных" in p for p in problems)


def test_submission_rejects_empty_or_external_model_paths(tmp_path):
    from experiments.submission import check

    manifest = tmp_path / "submission.json"
    manifest.write_text(json.dumps(dict(models=[])))
    assert check(tmp_path, run_models=False)[0]
    entry = dict(robot="ur5e", task="cup_plate", rl="../last.zip")
    manifest.write_text(json.dumps(dict(models=[entry])))
    assert any("относительный путь" in e for e in check(tmp_path, run_models=False)[0])


def test_approach_switch_and_frozen_carry():
    import torch
    from experiments.approach import Skills

    carry = torch.nn.Linear(41, 4)
    actor = Skills(carry)
    features = torch.zeros(3, 41)
    features[:, 6:8] = 0.9
    features[:, 22:25] = torch.tensor([0.3, -0.1, 0.432])
    # Далеко от чашки, у чашки, затем с закрытыми пальцами.
    features[1, 16:19] = features[1, 22:25]
    features[2, 6:8] = 0.3
    output = actor(features)
    torch.testing.assert_close(output[0], torch.zeros(4))
    torch.testing.assert_close(output[1:], carry(features[1:]))
    output.sum().backward()
    assert actor.gain.grad.abs().min() > 0
    assert all(p.grad is None and not p.requires_grad for p in carry.parameters())


def test_markdown_table():
    from experiments.summarize import markdown

    text = markdown([dict(a=1, b="x"), dict(a=2, b="y")])
    assert text.splitlines()[0] == "| a | b |" and len(text.splitlines()) == 4
