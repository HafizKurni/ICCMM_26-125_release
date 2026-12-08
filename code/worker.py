#!/usr/bin/env python3
"""Shared-queue training worker. One process per GPU; pops jobs from queue.txt."""
import fcntl
import os
import subprocess
import sys

GPU = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(HERE, "queue.txt")
LOCK = os.path.join(HERE, "queue.lock")
LOG = os.path.join(HERE, "logs", f"worker_gpu{GPU}.log")


def log(msg):
    with open(LOG, "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def pop():
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(QUEUE) as f:
                jobs = [ln.strip() for ln in f if ln.strip()]
            if not jobs:
                return None
            job = jobs[0]
            with open(QUEUE, "w") as f:
                f.write("\n".join(jobs[1:]) + ("\n" if len(jobs) > 1 else ""))
            return job
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def main():
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = GPU
    while True:
        job = pop()
        if job is None:
            log(f"[gpu{GPU}] queue empty, exiting")
            return
        model, seed, frac = job.split()
        log(f"[gpu{GPU}] start {model} seed={seed} frac={frac}")
        r = subprocess.run(
            [sys.executable, "digit_benchmark.py", "train",
             "--model", model, "--seed", seed, "--frac", frac],
            cwd=HERE, env=env,
        )
        log(f"[gpu{GPU}] finish {model} seed={seed} frac={frac} rc={r.returncode}")


if __name__ == "__main__":
    main()
