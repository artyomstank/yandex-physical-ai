"""Дообучение PPO для полного старта из ранней стадии переноса."""

import argparse
from experiments.approach import train

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reach-steps", type=int, default=16384)
    p.add_argument("--place-steps", type=int, default=8192)
    train(**vars(p.parse_args()))
