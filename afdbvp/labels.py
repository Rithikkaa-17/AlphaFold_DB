"""Variant labels from UniProt humsavar.txt (expert-curated, ClinVar-aligned classes).

Classes: LP/P -> 1 (pathogenic), LB/B -> 0 (benign); US (uncertain significance) is excluded.
"""
import re
import pandas as pd
from .chem import THREE2ONE

_LINE = re.compile(
    r"^(?P<gene>\S+)\s+(?P<acc>[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})\s+"
    r"(?P<ftid>\S+)\s+p\.(?P<ref>[A-Za-z]{3})(?P<pos>\d+)(?P<alt>[A-Za-z]{3})\s+"
    r"(?P<cat>LP/P|LB/B|US)\s+(?P<dbsnp>\S+)\s*(?P<disease>.*)$"
)


def parse_humsavar(path: str) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            m = _LINE.match(line.rstrip("\n"))
            if not m:
                continue
            d = m.groupdict()
            ref, alt = THREE2ONE.get(d["ref"].upper()), THREE2ONE.get(d["alt"].upper())
            if ref is None or alt is None:
                continue
            rows.append(dict(gene=d["gene"], acc=d["acc"], ftid=d["ftid"], ref=ref, pos=int(d["pos"]),
                             alt=alt, category=d["cat"], dbsnp=d["dbsnp"], disease=d["disease"].strip()))
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No variants parsed - check that the file is UniProt humsavar.txt")
    return df


def build_label_table(df: pd.DataFrame, min_variants: int = 10, max_proteins: int = 0, seed: int = 0) -> pd.DataFrame:
    """Keep labelled (non-US) variants, then proteins with >= min_variants labelled variants."""
    d = df[df["category"].isin(["LP/P", "LB/B"])].copy()
    d["y"] = (d["category"] == "LP/P").astype(int)
    d = d.drop_duplicates(subset=["acc", "pos", "ref", "alt"])
    cnt = d.groupby("acc").size()
    keep = cnt[cnt >= min_variants].index
    d = d[d["acc"].isin(keep)]
    if max_proteins and d["acc"].nunique() > max_proteins:
        accs = pd.Series(sorted(d["acc"].unique())).sample(max_proteins, random_state=seed)
        d = d[d["acc"].isin(set(accs))]
    d["variant_id"] = d["acc"] + "_" + d["ref"] + d["pos"].astype(str) + d["alt"]
    return d.reset_index(drop=True)
