"""Assemble the submission directory and run the pre-submission self-check.

Собирает каталог сдачи: четыре модели с соседними JSON, данные LeRobot целыми
каталогами, конфиги, логи, оценки, видео, код и REPORT.md; пишет submission.json.
Затем проверяет то, на чём чаще всего возвращают работу:

* у каждой модели есть соседний JSON и его sha256 совпадает с файлом;
* robot/task в метаданных совпадают с submission.json;
* sha256 сданного last.zip совпадает с expert_sha256 в provenance всех датасетов;
* каждая из четырёх моделей проходит оценку ``--episodes 1`` из каталога сдачи
  теми же путями, что в submission.json.

    python -m experiments.submission build --robot ur5e --task cup_plate --out submission
    python -m experiments.submission check submission
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from physical_ai.rl import sha256
from physical_ai.reset_states import bank_digest

ROOT = Path(__file__).resolve().parents[1]
CODE = ["physical_ai", "experiments", "scripts", "configs", "tests", "assets", "scenes",
        "README.md", "HOWTO.md", "THIRD_PARTY_NOTICES.md", "submission.example.json",
        "LICENSE", "Dockerfile", "pyproject.toml", "requirements.txt", "requirements-lock.txt", ".dockerignore"]
MODELS = {"rl": ("last.zip", "last.json"), "bc_baseline": ("best.ts", "best.json"),
          "bc_proprio": ("best.ts", "best.json"), "bc_robust": ("best.ts", "best.json")}
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")


def default_sources(robot, task):
    pair = f"runs/{robot}/{task}"
    return dict(
        rl=f"runs/ppo/experts/{robot}/{task}/last.zip",
        bc_baseline=f"{pair}/baseline/best.ts",
        bc_proprio=f"{pair}/proprio/best.ts",
        bc_robust=f"{pair}/robust_aug/best.ts",
    )


def copy(src, dest):
    src, dest = Path(src), Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dest, ignore=IGNORE, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dest)


def rel(path):
    """Destination inside the submission: keep project-relative layout."""
    path = Path(path).resolve()
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else Path(path.name)


def build(robot, task, out, sources, data_dirs, run_dirs, extra, report):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    pair = Path("artifacts") / robot / task
    entry = dict(robot=robot, task=task)
    for key, src in sources.items():
        folder = {"rl": "rl", "bc_baseline": "baseline", "bc_proprio": "proprio", "bc_robust": "robust"}[key]
        src = Path(src)
        dest = pair / folder / src.name
        copy(src, out / dest)
        copy(src.with_suffix(".json"), out / dest.with_suffix(".json"))
        entry[key] = dest.as_posix()
    for d in data_dirs:
        copy(d, out / rel(d))
    for d in run_dirs:
        # В каталоге прогонов оставляем метрики, настройки и видео.
        # Все четыре итоговые модели уже скопированы в artifacts.
        for f in Path(d).rglob("*"):
            skip = f.suffix in {".pt", ".ts", ".zip"}
            if f.is_file() and not skip:
                copy(f, out / rel(f))
    for item in CODE + list(extra):
        if (ROOT / item).exists():
            copy(ROOT / item, out / item)
    if report:
        copy(report, out / "REPORT.md")
    manifest = json.loads((ROOT / "submission.example.json").read_text())
    manifest["models"] = [entry]
    (out / "submission.json").write_text(json.dumps(manifest, indent=2))
    digests = {rel(d).as_posix(): bank_digest(out / rel(d)) for d in data_dirs}
    (out / "datasets.sha256.json").write_text(json.dumps(digests, indent=2) + "\n")
    return manifest


def check(sub_dir, data_dirs=None, run_models=True, timeout=1800):
    sub_dir = Path(sub_dir).resolve()
    manifest = json.loads((sub_dir / "submission.json").read_text())
    problems, notes = [], []
    if len(manifest.get("models", [])) != 1:
        return ["submission.json must contain exactly one model entry"], notes
    if not (sub_dir / manifest.get("report", "REPORT.md")).is_file():
        problems.append("REPORT.md is missing")
    entry = manifest["models"][0]
    robot, task = entry["robot"], entry["task"]
    for key, (model_name, meta_name) in MODELS.items():
        path = sub_dir / entry.get(key, "")
        if Path(entry.get(key, "")).is_absolute() or not path.resolve().is_relative_to(sub_dir):
            problems.append(f"{key}: ожидается относительный путь внутри каталога сдачи")
            continue
        if not entry.get(key) or not path.is_file():
            problems.append(f"{key}: model file missing: {entry.get(key)}")
            continue
        if path.name != model_name:
            notes.append(f"{key}: file is {path.name}, expected name {model_name}")
        meta_path = path.with_suffix(".json")
        if not meta_path.is_file():
            problems.append(f"{key}: sidecar JSON missing: {meta_path.relative_to(sub_dir)}")
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("sha256") != sha256(path):
            problems.append(f"{key}: sha256 in {meta_path.name} does not match the model file")
        if (meta.get("robot"), meta.get("task")) != (robot, task):
            problems.append(f"{key}: metadata robot/task {meta.get('robot')}/{meta.get('task')} != {robot}/{task}")
    rl_path = sub_dir / entry.get("rl", "")
    if rl_path.resolve().is_relative_to(sub_dir) and rl_path.is_file():
        rl_sha = sha256(rl_path)
        datasets = data_dirs or [p.parent.parent for p in sub_dir.glob("data/**/meta/provenance.jsonl")]
        checksums = sub_dir / "datasets.sha256.json"
        if checksums.exists():
            for name, expected in json.loads(checksums.read_text()).items():
                directory = sub_dir / name
                if not directory.resolve().is_relative_to(sub_dir) or not directory.is_dir():
                    problems.append(f"Не найден каталог данных в комплекте: {name}")
                elif bank_digest(directory) != expected:
                    problems.append(f"Изменилась контрольная сумма данных: {name}")
                else:
                    notes.append(f"{name}: SHA-256 каталога совпадает")
        if not datasets:
            notes.append("no LeRobot datasets inside the submission (links must be in REPORT.md)")
        for d in datasets:
            d = Path(d)
            experts = {json.loads(x)["expert_sha256"]
                       for x in (d / "meta/provenance.jsonl").read_text().splitlines() if x.strip()}
            if experts != {rl_sha}:
                problems.append(f"{d}: expert_sha256 {sorted(experts)} != submitted last.zip {rl_sha}")
            else:
                notes.append(f"{d.relative_to(sub_dir) if d.is_relative_to(sub_dir) else d}: expert sha256 OK")
    if run_models and not problems:
        for key in MODELS:
            kind = "rl" if key == "rl" else "bc"
            cmd = [sys.executable, "-m", "physical_ai.evaluate", "--robot", robot, "--task", task,
                   "--kind", kind, "--checkpoint", entry[key], "--episodes", "1", "--seed", "60000",
                   "--out", f"selfcheck/{key}.json"]
            proc = subprocess.run(cmd, cwd=sub_dir, capture_output=True, text=True, timeout=timeout)
            if proc.returncode:
                problems.append(f"{key}: evaluation failed:\n{proc.stderr[-2000:]}")
            else:
                result = json.loads((sub_dir / "selfcheck" / f"{key}.json").read_text())
                notes.append(f"{key}: runs from submission dir (1 episode, success={result['successes']})")
        # Сохраняем JSON и CSV контрольных эпизодов рядом с комплектом.
    return problems, notes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--robot", default="ur5e")
    b.add_argument("--task", default="cup_plate")
    b.add_argument("--out", default="submission")
    for key in MODELS:
        b.add_argument("--" + key.replace("_", "-"))
    b.add_argument("--data", nargs="*", help="LeRobot dirs (default: data/<robot>/<task>/*)")
    b.add_argument("--runs", nargs="*", help="run dirs with logs/evals (default: runs/<robot>/<task>, runs/ppo*)")
    b.add_argument("--extra", nargs="*", default=["results"])
    b.add_argument("--report", default="REPORT.md")
    b.add_argument("--skip-check", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("dir")
    c.add_argument("--no-run", action="store_true", help="file checks only, no 1-episode evaluation")
    a = p.parse_args()
    if a.cmd == "build":
        sources = default_sources(a.robot, a.task)
        for key in MODELS:
            sources[key] = getattr(a, key) or sources[key]
        data = a.data if a.data is not None else sorted(
            str(d.relative_to(ROOT)) for d in (ROOT / "data" / a.robot / a.task).glob("*") if (d / "meta").is_dir())
        runs = a.runs if a.runs is not None else [f"runs/{a.robot}/{a.task}"] + sorted(
            str(d.relative_to(ROOT)) for d in (ROOT / "runs").glob("ppo*") if d.is_dir())
        report = a.report if Path(a.report).exists() else None
        if report is None:
            print("WARNING: REPORT.md not found; add it before sending")
        build(a.robot, a.task, a.out, sources, data, runs, a.extra, report)
        print(f"Built {a.out}")
        directory = a.out
        run_models = not a.skip_check
    else:
        directory, run_models = a.dir, not a.no_run
    problems, notes = check(directory, run_models=run_models)
    for n in notes:
        print("  ok  ", n)
    for pr in problems:
        print("  FAIL", pr)
    print("Self-check:", "PASSED" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
