#!/usr/bin/env python3
"""Step 1 - download labels (UniProt humsavar) and AlphaFold DB models (PDB + PAE) for the selected proteins.

Run on a machine with normal internet access:
    python 01_download_data.py --out data --min-variants 10 --max-proteins 1500
Writes data/labels.csv, data/afdb/*.pdb, data/afdb/*.json and data/manifest.csv (versions + SHA-256).
"""
import argparse, hashlib, os, time, sys
import pandas as pd
import requests
from afdbvp.labels import parse_humsavar, build_label_table

HUMSAVAR = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/docs/humsavar.txt"
AFDB_API = "https://alphafold.ebi.ac.uk/api/prediction/{acc}"


def get(url, retries=4, **kw):
    for k in range(retries):
        try:
            r = requests.get(url, timeout=60, **kw)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if k == retries - 1:
                print(f"  failed {url}: {e}", file=sys.stderr)
                return None
            time.sleep(2 ** k)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--humsavar", default=None, help="local humsavar.txt (skips download)")
    ap.add_argument("--min-variants", type=int, default=10)
    ap.add_argument("--max-proteins", type=int, default=1500, help="0 = all")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/afdb", exist_ok=True)

    hs = a.humsavar or f"{a.out}/humsavar.txt"
    if not a.humsavar:
        r = get(HUMSAVAR)
        if r is None:
            sys.exit("Could not download humsavar.txt - download it manually and pass --humsavar")
        open(hs, "wb").write(r.content)
    labels = build_label_table(parse_humsavar(hs), a.min_variants, a.max_proteins, a.seed)
    print(f"{len(labels)} labelled variants in {labels['acc'].nunique()} proteins "
          f"(pathogenic fraction {labels['y'].mean():.3f})")

    manifest, ok = [], set()
    for i, acc in enumerate(sorted(labels["acc"].unique()), 1):
        r = get(AFDB_API.format(acc=acc))
        if r is None:
            continue
        entry = r.json()[0]
        pdb_url, pae_url = entry.get("pdbUrl"), entry.get("paeDocUrl")
        ver = entry.get("latestVersion", "NA")
        pdb_path = f"{a.out}/afdb/AF-{acc}-F1-model_v{ver}.pdb"
        pae_path = f"{a.out}/afdb/AF-{acc}-F1-pae_v{ver}.json"
        for url, path in ((pdb_url, pdb_path), (pae_url, pae_path)):
            if url and not os.path.exists(path):
                rr = get(url)
                if rr is not None:
                    open(path, "wb").write(rr.content)
        if os.path.exists(pdb_path):
            ok.add(acc)
            manifest.append(dict(acc=acc, version=ver, pdb=pdb_path,
                                 pae=pae_path if os.path.exists(pae_path) else "", sha256=sha(pdb_path),
                                 sequence_checksum=entry.get("sequenceChecksum", "")))
        if i % 50 == 0:
            print(f"  {i} proteins processed")
        time.sleep(0.1)  # be polite to the public API
    labels = labels[labels["acc"].isin(ok)]
    labels.to_csv(f"{a.out}/labels.csv", index=False)
    pd.DataFrame(manifest).to_csv(f"{a.out}/manifest.csv", index=False)
    print(f"Done: {len(ok)} proteins with AlphaFold models, {len(labels)} variants -> {a.out}/labels.csv")


if __name__ == "__main__":
    main()
