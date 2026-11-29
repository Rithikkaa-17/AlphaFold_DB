#!/usr/bin/env python3
"""Step 2 - extract structure-derived features for every labelled variant.

    python 02_extract_features.py --data data --out data/features.csv.gz --workers 2
"""
import argparse, os, sys
from multiprocessing import Pool
import pandas as pd
from afdbvp.features import residue_table, variant_features


def work(args):
    acc, pdb, pae = args
    try:
        return acc, residue_table(acc, pdb, pae or None), None
    except Exception as e:  # keep going on a bad file
        return acc, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/features.csv.gz")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    labels = pd.read_csv(f"{a.data}/labels.csv")
    man = pd.read_csv(f"{a.data}/manifest.csv").fillna("")
    jobs = [(r.acc, r.pdb, r.pae) for r in man.itertuples() if r.acc in set(labels["acc"])]
    with Pool(a.workers) as pool:
        res = pool.map(work, jobs, chunksize=1)
    tabs, skipped = [], []
    for acc, t, err in res:
        (tabs.append(t) if t is not None else skipped.append((acc, err)))
    if not tabs:
        sys.exit("No residue tables produced")
    resdf = pd.concat(tabs, ignore_index=True)
    feats, dropped = variant_features(labels, resdf)
    feats.to_csv(a.out, index=False)
    print(f"{len(feats)} variants / {feats['acc'].nunique()} proteins -> {a.out}")
    print(f"dropped {dropped} variants (position outside model or reference residue mismatch); "
          f"skipped {len(skipped)} proteins: {skipped[:5]}")


if __name__ == "__main__":
    main()
