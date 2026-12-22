"""A plain toy loop with no Hibernus imports."""

import argparse
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--step-seconds", type=float, default=0.5)
    args = parser.parse_args()

    for step in range(1, args.steps + 1):
        time.sleep(args.step_seconds)
        print(f"step {step}", flush=True)


if __name__ == "__main__":
    main()
