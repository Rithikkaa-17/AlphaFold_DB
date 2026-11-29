#!/usr/bin/env python3
"""SYNTHETIC data generator - ONLY for smoke-testing that the pipeline runs end to end.
Nothing produced from this data is a scientific result. Usage: python tests/make_synthetic.py data_synth
"""
import json, os, sys
import numpy as np
import pandas as pd
from afdbvp.chem import AA_ORDER, ONE2THREE

out = sys.argv[1] if len(sys.argv) > 1 else "data_synth"
os.makedirs(f"{out}/afdb", exist_ok=True)
rng = np.random.default_rng(0)
labels, manifest = [], []
for k in range(40):
    acc = f"P{10000 + k}"
    n = int(rng.integers(120, 260))
    steps = rng.normal(size=(n, 3)); steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    for i in range(1, n):  # persistent random walk, 3.8 A steps
        steps[i] = 0.2 * steps[i - 1] + 0.8 * steps[i]; steps[i] /= np.linalg.norm(steps[i])
    ca = np.cumsum(steps * 3.8, axis=0)
    seq = rng.choice(list(AA_ORDER), size=n)
    pl = np.clip(rng.normal(80, 15, n), 20, 99)
    pl[: int(0.1 * n)] = rng.uniform(25, 45, int(0.1 * n))
    lines = []
    a = 1
    for i in range(n):
        for name, el, off in (("N", "N", (-1.4, 0, 0)), ("CA", "C", (0, 0, 0)), ("C", "C", (1.5, 0.3, 0)),
                              ("O", "O", (2.3, 1.0, 0)), ("CB", "C", tuple(rng.normal(0, 1, 3).clip(-1.5, 1.5)))):
            if name == "CB" and seq[i] == "G":
                continue
            x, y, z = ca[i] + np.array(off)
            lines.append("ATOM  %5d  %-3s %3s A%4d    %8.3f%8.3f%8.3f  1.00%6.2f           %2s" %
                         (a, name, ONE2THREE[seq[i]], i + 1, x, y, z, pl[i], el)); a += 1
    pdb = f"{out}/afdb/AF-{acc}-F1-model_v4.pdb"
    open(pdb, "w").write("\n".join(lines) + "\nEND\n")
    pae = np.abs(rng.normal(6, 4, (n, n))).clip(0.2, 31)
    pae = 0.5 * (pae + pae.T)
    pj = f"{out}/afdb/AF-{acc}-F1-pae_v4.json"
    json.dump([{"predicted_aligned_error": np.round(pae, 2).tolist()}], open(pj, "w"))
    manifest.append(dict(acc=acc, version=4, pdb=pdb, pae=pj, sha256="", sequence_checksum=""))
    for _ in range(int(rng.integers(15, 40))):
        pos = int(rng.integers(1, n + 1)); ref = seq[pos - 1]
        alt = rng.choice([x for x in AA_ORDER if x != ref])
        z = 0.04 * (pl[pos - 1] - 70) + rng.normal(0, 1.2) + (0.6 if alt in "PGW" else 0)
        labels.append(dict(gene=f"G{k}", acc=acc, ftid="VAR_0", ref=ref, pos=pos, alt=alt,
                           category="LP/P" if z > 0.1 else "LB/B", dbsnp="-", disease="synthetic",
                           y=int(z > 0.1), variant_id=f"{acc}_{ref}{pos}{alt}"))
pd.DataFrame(labels).drop_duplicates("variant_id").to_csv(f"{out}/labels.csv", index=False)
pd.DataFrame(manifest).to_csv(f"{out}/manifest.csv", index=False)
print("synthetic data written to", out)
