"""
relabel.py - Re-check the correct / incorrect labels without re-running the model.

Applies the current rules in collect.is_correct to every runs/*.jsonl file and writes the
updated labels back to the .jsonl and to the matching .npz (field y). A backup of the
original file is kept as .orig the first time a file changes. Safe to run more than once.

The rules were tightened after a manual label check found these cases:
  - calling codes with a 00 prefix ("0086") were counted as wrong
  - full phone numbers ("1-800-325-7664") matched "+1" and were counted as right
  - continent spellings such as "Europa" or "Afrik'de" were counted as wrong
  - Unicode digits ("22６", "29₁") were not recognised

Usage:  python relabel.py --run-dir runs
"""
import argparse
import glob
import json
import os
import shutil

from collect import is_correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs")
    args = ap.parse_args()

    for path in sorted(glob.glob(os.path.join(args.run_dir, "*.jsonl"))):
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        changes = []
        for r in recs:
            new = int(is_correct(r["answer"], r["gold"], r["question"]))
            if new != r["correct"]:
                changes.append((r["id"], r["answer"], r["correct"], new))
                r["correct"] = new
        name = os.path.basename(path)
        acc = sum(r["correct"] for r in recs) / len(recs)
        print(f"{name}: {len(changes)} labels changed, new accuracy={acc:.3f}")
        for cid, ans, old, new in changes:
            print(f"    {cid:14s} {'wrong->right' if new else 'right->wrong'}  {ans!r}")
        if not changes:
            continue

        if not os.path.exists(path + ".orig"):
            shutil.copy(path, path + ".orig")
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        npz = path[:-len(".jsonl")] + ".npz"
        if os.path.exists(npz):
            import numpy as np
            d = dict(np.load(npz))
            by_id = {r["id"]: r["correct"] for r in recs}
            d["y"] = np.array([by_id[str(i)] for i in d["ids"]])
            np.savez_compressed(npz, **d)


if __name__ == "__main__":
    main()
