"""Measure how often it works: many random scenes, with and without looking again.

Run:  python test.py            -> 50 scenes for each case, saves results.csv
"""
import csv
import multiprocessing as mp
import sys

from sort import sort_scene

FIRST_SEED = 100            # scenes 0 to 19 were used while writing the code, so we do not test on them


def one(job):
    seed, look_again, error_cm = job
    return list(sort_scene(seed, look_again, error_cm / 100)[0].values())


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    rows = []
    with mp.get_context("spawn").Pool() as pool:
        for error_cm in (0, 1, 2, 3):
            for look_again in (False, True):
                results = pool.map(one, [(s, look_again, error_cm) for s in range(FIRST_SEED, FIRST_SEED + n)])
                cubes, scenes = sum(map(sum, results)), sum(map(all, results))
                rows.append([error_cm, "yes" if look_again else "no", cubes, 3 * n, scenes, n])
                bad = [FIRST_SEED + i for i, r in enumerate(results) if not all(r)]
                print(f"camera error {error_cm} cm, looks again: {rows[-1][1]:3}  "
                      f"cubes {cubes}/{3 * n}  full scenes {scenes}/{n}  failed seeds: {bad}", flush=True)
    with open("results.csv", "w", newline="") as f:
        csv.writer(f).writerows([["camera_error_cm", "looks_again", "cubes_sorted", "cubes",
                                  "scenes_sorted", "scenes"], *rows])
