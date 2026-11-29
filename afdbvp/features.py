"""Structure-derived feature extraction from AlphaFold DB models (PDB + PAE JSON).

Feature groups (column prefixes):
  conf_  : AlphaFold confidence (pLDDT / PAE)
  geo_   : 3D geometry (burial, half-sphere exposure, SASA, secondary-structure proxy)
  graph_ : residue-contact-graph descriptors and neighbourhood chemistry
  sub_   : amino-acid substitution descriptors
  prot_  : protein-level context
"""
import json
import gzip
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

from .chem import (THREE2ONE, MAX_ASA, KD, VOL, CHARGE, AROMATIC, blosum62)

RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90}
MAX_RES = 2700  # AlphaFold DB splits longer proteins into fragments


# --------------------------------------------------------------------------- parsing
def parse_pdb(path: str) -> dict:
    opener = gzip.open if str(path).endswith(".gz") else open
    index, resname, resseq, ca, cb, plddt = {}, [], [], [], [], []
    axyz, ares, arad = [], [], []
    with opener(path, "rt") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            name = line[12:16].strip()
            res3 = line[17:20].strip()
            key = (line[21], int(line[22:26]), line[26])
            el = (line[76:78].strip() or name[0]).upper()
            if el == "H":
                continue
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            if key not in index:
                index[key] = len(resname)
                resname.append(THREE2ONE.get(res3, "X"))
                resseq.append(key[1])
                ca.append([np.nan] * 3)
                cb.append([np.nan] * 3)
                plddt.append(np.nan)
            i = index[key]
            if name == "CA":
                ca[i] = xyz
                plddt[i] = float(line[60:66])
            elif name == "CB":
                cb[i] = xyz
            axyz.append(xyz)
            ares.append(i)
            arad.append(RADII.get(el, 1.7))
    ca = np.array(ca, float)
    cb = np.array(cb, float)
    miss = np.isnan(cb).any(axis=1)
    cb[miss] = ca[miss]  # glycine: use CA
    return dict(resname=np.array(resname), resseq=np.array(resseq), ca=ca, cb=cb, plddt=np.array(plddt),
                axyz=np.array(axyz), ares=np.array(ares), arad=np.array(arad))


def load_pae(path):
    if path is None:
        return None
    try:
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            obj = json.load(fh)
        if isinstance(obj, list):
            obj = obj[0]
        m = np.array(obj["predicted_aligned_error"], float)
        return m
    except Exception:
        return None


# --------------------------------------------------------------------------- geometry
def _sphere(n=96):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5 ** 0.5) * k
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


def residue_sasa(axyz, arad, ares, n_res, probe=1.4, n_points=96):
    """Shrake-Rupley solvent accessible surface area per residue."""
    pts = _sphere(n_points)
    rext = arad + probe
    tree = cKDTree(axyz)
    nbrs = tree.query_ball_point(axyz, r=rext + rext.max())
    sasa = np.zeros(len(axyz))
    for i, nb in enumerate(nbrs):
        idx = np.array([j for j in nb if j != i], dtype=int)
        sp = axyz[i] + rext[i] * pts
        if len(idx):
            d = np.linalg.norm(sp[:, None, :] - axyz[idx][None, :, :], axis=2)
            buried = (d < rext[idx][None, :]).any(axis=1)
            frac = 1.0 - buried.mean()
        else:
            frac = 1.0
        sasa[i] = 4 * np.pi * rext[i] ** 2 * frac
    return np.bincount(ares, weights=sasa, minlength=n_res)


def ss_proxy(ca):
    """Crude helix/strand proxy from C-alpha i->i+k distances (no DSSP dependency)."""
    n = len(ca)
    helix = np.zeros(n)
    strand = np.zeros(n)

    def d(i, k):
        return np.linalg.norm(ca[i] - ca[i + k]) if i + k < n else np.nan

    for i in range(n):
        d3, d4, d2 = d(i, 3), d(i, 4), d(i, 2)
        if np.isfinite(d3) and np.isfinite(d4) and 4.5 < d3 < 5.7 and 5.8 < d4 < 6.9:
            helix[i:i + 4] = 1
        if np.isfinite(d2) and np.isfinite(d3) and d2 > 6.0 and d3 > 8.5:
            strand[i:i + 3] = 1
    return helix, strand


def _window(a, w, fn):
    out = np.zeros(len(a))
    for i in range(len(a)):
        seg = a[max(0, i - w): i + w + 1]
        out[i] = fn(seg)
    return out


def residue_table(acc: str, pdb_path: str, pae_path=None, n_points=96) -> pd.DataFrame:
    s = parse_pdb(pdb_path)
    n = len(s["resname"])
    if n > MAX_RES:
        raise ValueError(f"{acc}: {n} residues exceeds {MAX_RES}")
    ca, cb, pl = s["ca"], s["cb"], s["plddt"]
    pae = load_pae(pae_path)
    if pae is not None and pae.shape != (n, n):
        pae = None
    tree = cKDTree(ca)
    treecb = cKDTree(cb)

    t = pd.DataFrame({"acc": acc, "pos": s["resseq"], "aa": s["resname"]})
    # ---- confidence
    t["conf_plddt"] = pl
    t["conf_plddt_w5"] = _window(pl, 2, np.nanmean)
    t["conf_plddt_w11"] = _window(pl, 5, np.nanmean)
    t["conf_plddt_min11"] = _window(pl, 5, np.nanmin)
    t["conf_lowfrac_w11"] = _window((pl < 50).astype(float), 5, np.mean)
    low = np.where(pl < 50)[0]
    if len(low):
        dist3d = cKDTree(ca[low]).query(ca, k=1)[0]
        seqd = np.abs(np.arange(n)[:, None] - low[None, :]).min(axis=1)
    else:
        dist3d = np.full(n, 50.0)
        seqd = np.full(n, float(n))
    t["conf_dist_lowconf_3d"] = np.minimum(dist3d, 50.0)
    t["conf_dist_lowconf_seq"] = seqd
    nb10 = tree.query_ball_point(ca, r=10.0)
    if pae is not None:
        sym = 0.5 * (pae + pae.T)
        t["conf_pae_row_mean"] = sym.mean(axis=1)
        t["conf_pae_local_mean"] = [sym[i, [j for j in nb if abs(j - i) > 2]].mean()
                                    if any(abs(j - i) > 2 for j in nb) else np.nan for i, nb in enumerate(nb10)]
    else:
        t["conf_pae_row_mean"] = np.nan
        t["conf_pae_local_mean"] = np.nan
    # ---- geometry
    for r in (8, 10, 12):
        cnt = np.array([len(x) - 1 for x in treecb.query_ball_point(cb, r=float(r))])
        t[f"geo_cb_n{r}"] = cnt
    u = cb - ca
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    u = np.divide(u, norm, out=np.zeros_like(u), where=norm > 1e-6)
    up = np.zeros(n)
    down = np.zeros(n)
    for i, nb in enumerate(tree.query_ball_point(ca, r=13.0)):
        nb = [j for j in nb if j != i]
        if nb:
            dots = (ca[nb] - ca[i]) @ u[i]
            up[i] = (dots > 0).sum()
            down[i] = (dots <= 0).sum()
    t["geo_hse_up"], t["geo_hse_down"] = up, down
    sasa = residue_sasa(s["axyz"], s["arad"], s["ares"], n, n_points=n_points)
    maxasa = np.array([MAX_ASA.get(a, 200.0) for a in s["resname"]])
    t["geo_rsa"] = np.clip(sasa / maxasa, 0, 1.5)
    h, e = ss_proxy(ca)
    t["geo_ss_helix"], t["geo_ss_strand"] = h, e
    # ---- graph (8 A C-alpha contact graph)
    pairs = tree.query_pairs(8.0, output_type="ndarray")
    if len(pairs):
        r_ = np.r_[pairs[:, 0], pairs[:, 1]]
        c_ = np.r_[pairs[:, 1], pairs[:, 0]]
        A = coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(n, n)).tocsr()
        dist = shortest_path(A, method="D", unweighted=True, directed=False)
        fin = np.isfinite(dist)
        reach = fin.sum(axis=1) - 1
        tot = np.where(fin, dist, 0).sum(axis=1)
        clo = np.divide(reach, tot, out=np.zeros(n), where=tot > 0) * (reach / max(n - 1, 1))
        deg = np.asarray(A.sum(axis=1)).ravel()
    else:
        clo, deg = np.zeros(n), np.zeros(n)
    t["graph_degree8"], t["graph_closeness"] = deg, clo
    hyd = np.array([KD.get(a, 0.0) for a in s["resname"]])
    chg = np.array([CHARGE.get(a, 0.0) for a in s["resname"]])
    t["graph_nb_plddt10"] = [np.nanmean(pl[[j for j in nb if j != i]]) if len(nb) > 1 else np.nan for i, nb in enumerate(nb10)]
    t["graph_nb_hydro10"] = [hyd[[j for j in nb if j != i]].mean() if len(nb) > 1 else 0.0 for i, nb in enumerate(nb10)]
    t["graph_nb_charge10"] = [chg[[j for j in nb if j != i]].sum() if len(nb) > 1 else 0.0 for i, nb in enumerate(nb10)]
    # ---- protein level
    t["prot_len"] = n
    t["prot_lowfrac"] = float((pl < 50).mean())
    t["prot_mean_plddt"] = float(np.nanmean(pl))
    t["prot_relpos"] = np.arange(n) / max(n - 1, 1)
    return t


# --------------------------------------------------------------------------- substitution
def substitution_features(ref: str, alt: str) -> dict:
    return {
        "sub_blosum62": blosum62(ref, alt),
        "sub_d_hydro": KD.get(alt, np.nan) - KD.get(ref, np.nan),
        "sub_d_vol": VOL.get(alt, np.nan) - VOL.get(ref, np.nan),
        "sub_d_charge": CHARGE.get(alt, np.nan) - CHARGE.get(ref, np.nan),
        "sub_ref_hydro": KD.get(ref, np.nan), "sub_alt_hydro": KD.get(alt, np.nan),
        "sub_ref_vol": VOL.get(ref, np.nan), "sub_alt_vol": VOL.get(alt, np.nan),
        "sub_to_pro": float(alt == "P"), "sub_from_pro": float(ref == "P"),
        "sub_to_gly": float(alt == "G"), "sub_from_gly": float(ref == "G"),
        "sub_from_cys": float(ref == "C"), "sub_to_cys": float(alt == "C"),
        "sub_arom_change": float((ref in AROMATIC) != (alt in AROMATIC)),
    }


def variant_features(labels: pd.DataFrame, res: pd.DataFrame):
    """Join variant rows with their residue-level structural features.

    Returns (feature table, number of variants dropped for position/reference mismatch).
    """
    m = labels.merge(res, on=["acc", "pos"], how="left")
    n0 = len(m)
    bad = m["aa"].isna() | (m["aa"] != m["ref"])
    m = m[~bad].copy()
    sub = pd.DataFrame([substitution_features(r, a) for r, a in zip(m["ref"], m["alt"])], index=m.index)
    m = pd.concat([m, sub], axis=1)
    return m, int(n0 - len(m))


FEATURE_PREFIXES = ("conf_", "geo_", "graph_", "sub_", "prot_")


def feature_columns(df: pd.DataFrame):
    return [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]


def feature_groups(cols):
    g = {}
    for c in cols:
        g.setdefault(c.split("_", 1)[0], []).append(c)
    return g
