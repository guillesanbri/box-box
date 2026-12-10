"""Paired comparison of eval runs on the same items (Acc@0.5, or the "correct" field of
scripts/run_general_eval.py's files).

Each run is compared with the first one (the reference), on the items both have:
  - the difference in Acc@0.5 with a 95% paired bootstrap interval (the items are
    resampled together, so item difficulty cancels out),
  - the items only one of the two gets right, and McNemar's exact test on them
    (two-sided binomial test: are "only A" and "only B" equally likely?).

Usage:
  uv run scripts/compare_runs.py REFERENCE.jsonl OTHER.jsonl [OTHER.jsonl ...]
"""

import argparse
import json
import math
import random
from pathlib import Path

IOU_THRESHOLD = 0.5
N_BOOTSTRAP = 10_000


def correct_by_id(path):
    """{item id: 1 if right else 0} for one run file: IoU >= 0.5, or its "correct" field."""
    records = [json.loads(line) for line in path.open()]
    if "correct" in records[0]:
        return {r["id"]: r["correct"] for r in records}
    return {r["id"]: int(r["iou"] >= IOU_THRESHOLD) for r in records}


def bootstrap_interval(differences, seed=0):
    """95% interval of the mean of the per-item differences, by resampling the items."""
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(N_BOOTSTRAP))
    return means[int(0.025 * N_BOOTSTRAP)], means[int(0.975 * N_BOOTSTRAP)]


def mcnemar_exact(only_a, only_b):
    """Two-sided p-value: probability of a split at least this uneven if each
    disagreement were a fair coin flip."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("others", type=Path, nargs="+")
    args = parser.parse_args()

    reference = correct_by_id(args.reference)
    print(f"reference: {args.reference} (Acc@0.5 {sum(reference.values()) / len(reference):.3f}, {len(reference)} items)")
    print("| run | n | Acc@0.5 | ref Acc@0.5 | diff | 95% CI | only run | only ref | McNemar p |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in args.others:
        other = correct_by_id(path)
        ids = sorted(reference.keys() & other.keys())
        differences = [other[i] - reference[i] for i in ids]
        low, high = bootstrap_interval(differences)
        only_other = sum(d == 1 for d in differences)
        only_reference = sum(d == -1 for d in differences)
        accuracy = sum(other[i] for i in ids) / len(ids)
        reference_accuracy = sum(reference[i] for i in ids) / len(ids)
        print(f"| {path} | {len(ids)} | {accuracy:.3f} | {reference_accuracy:.3f} | {accuracy - reference_accuracy:+.3f} "
              f"| [{low:+.3f}, {high:+.3f}] | {only_other} | {only_reference} "
              f"| {mcnemar_exact(only_other, only_reference):.3f} |")


if __name__ == "__main__":
    main()
