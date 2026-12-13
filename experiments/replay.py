"""Видео, снимки и измерения для разбора одного уже оценённого эпизода UR5e."""

import argparse
import csv
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image
import torch

from physical_ai.env import ManipulationEnv
from physical_ai.evaluate import checkpoint_policy


def replay(result_path, seed, out, frames, checkpoint=None):
    result = json.loads(Path(result_path).read_text())
    row = next(r for r in result["episodes"] if r["seed"] == seed)
    if (result["robot"], result["task"]) != ("ur5e", "cup_plate"):
        raise ValueError("Разбор рассчитан на UR5e и одну чашку")
    policy, observation, meta = checkpoint_policy(
        checkpoint or result["checkpoint"], result["kind"], result["robot"], result["task"]
    )
    if meta["sha256"] != result["checkpoint_sha256"]:
        raise ValueError("Модель изменилась после оценки")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    trace = []
    with ManipulationEnv(parameters=result["parameters"], max_steps=result["max_steps"]) as env:
        state, _ = env.reset(seed=seed)
        if hasattr(policy, "reset"):
            with torch.no_grad():
                policy.reset()
        with mujoco.Renderer(env.model, 480, 640) as view, imageio.get_writer(
            out / "episode.mp4", fps=20, codec="libx264", quality=8
        ) as video:
            for step in range(result["max_steps"] + 1):
                # Для видео используем ту же камеру. На вход BC идёт штатный кадр 84×84.
                view.update_scene(env.data, camera="overview")
                rgb = view.render()
                video.append_data(rgb)
                cup = env.data.body("cup0")
                grip = env.data.site("grasp").xpos
                trace.append(dict(
                    step=step, cup_z=float(cup.xpos[2]),
                    distance_xy=float(np.linalg.norm(cup.xpos[:2] - env.goals[0, :2])),
                    upright=float(cup.xmat[8]), grip_z=float(grip[2]),
                    grip_distance=float(np.linalg.norm(grip - cup.xpos)),
                    jaw_min=float(min(env.data.qpos[env.jaw_q])), stable=env.stable_steps,
                ))
                if step == 0 or step in frames:
                    Image.fromarray(rgb).save(out / f"step_{step}.png")
                if step and (done or truncated):
                    Image.fromarray(rgb).save(out / "end.png")
                    break
                obs = state if observation == "state" else env.bc_observation()
                state, _, done, truncated, info = env.step(policy(obs))
    if (step, bool(info["is_success"]), info["failure"]) != (
        row["steps"], row["success"], row["failure"]
    ):
        raise RuntimeError("Результат воспроизведения отличается от оценки")
    with (out / "trace.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=trace[0].keys())
        writer.writeheader()
        writer.writerows(trace)
    print(result_path, seed, row, "max_z", max(t["cup_z"] for t in trace), trace[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result")
    parser.add_argument("seed", type=int)
    parser.add_argument("out")
    parser.add_argument("--frames", type=int, nargs="*", default=[])
    parser.add_argument("--checkpoint", help="Путь к той же модели после переноса в комплект сдачи")
    args = parser.parse_args()
    replay(args.result, args.seed, args.out, args.frames, args.checkpoint)
