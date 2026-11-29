#!/usr/bin/env python3
"""Colour block diagram, flowchart and nested-CV/stacking schematic (matplotlib, 300 dpi)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"

NAVY, BLUE, TEAL, ORANGE, PURPLE, GREEN, RED, GREY = "#1F4E79", "#2F80C9", "#17A2A2", "#F0922B", "#7B3FA0", "#2E8B57", "#C0392B", "#5D6D7E"
LBLUE, LTEAL, LORANGE, LPURPLE, LGREEN, LRED, LGREY = "#DCEBFA", "#D5F1F1", "#FDE9D0", "#EADCF4", "#D8F0E2", "#F8D9D5", "#E8ECEF"


def box(ax, x, y, w, h, text, fc, ec, fs=9, tc="#111", bold=False, r=1.2, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.25)


def header(ax, x, y, w, h, text, color, fs=10.5):
    box(ax, x, y, w, h, text, color, color, fs=fs, tc="white", bold=True, r=1.2)


def arrow(ax, p, q, color="#34495E", lw=2.0, style="-|>", rad=0.0, ms=14):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def diamond(ax, cx, cy, w, h, text, fc, ec, fs=8.5):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], closed=True, fc=fc, ec=ec, lw=1.6))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.2)


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 98, title, ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)
    return fig, ax


# =============================================================== Figure 1: colour block diagram
def fig_block():
    fig, ax = canvas(16, 8.2, "AFDB-VP framework: confidence-aware structural learning on AlphaFold DB models")
    cols = [  # x, width, color, light, title
        (1.0, 14.5, BLUE, LBLUE, "1  Data sources"),
        (18.0, 12.5, TEAL, LTEAL, "2  Curation & QC"),
        (33.0, 19.5, ORANGE, LORANGE, "3  Feature engineering"),
        (55.0, 12.5, PURPLE, LPURPLE, "4  Level-0 learners"),
        (70.0, 13.0, GREEN, LGREEN, "5  Stack + calibrate"),
        (85.5, 13.5, RED, LRED, "6  Outputs"),
    ]
    top, hh = 83, 5.5
    for x, w, c, lc, t in cols:
        header(ax, x, top, w, hh, t, c, 10)
        ax.add_patch(FancyBboxPatch((x, 22), w, top - 23.5, boxstyle="round,pad=0,rounding_size=1.2", fc=lc, ec=c, lw=1.2, alpha=.55))
    # 1 data
    box(ax, 2, 66, 12.5, 13, "AlphaFold DB v4\n200M+ predicted\nstructures\n(PDB / mmCIF)", "white", BLUE, 8.5)
    box(ax, 2, 50, 12.5, 12.5, "Per-residue\npLDDT +\nPAE matrix (JSON)", "white", BLUE, 8.5)
    box(ax, 2, 31, 12.5, 15, "UniProt humsavar\nclinical labels\nLP/P = 1\nLB/B = 0\n(US excluded)", "white", BLUE, 8.5)
    # 2 curation
    for i, t in enumerate(["Disease proteins\nwith >=10 labelled\nvariants", "Fragment <=2700 aa\nreference residue\nmatches model", "Protein-level\nidentity kept for\ngrouped splitting"]):
        box(ax, 19, 66 - i * 14.5, 10.5, 12.3, t, "white", TEAL, 8)
    # 3 features
    feats = [("Confidence  (conf_)", "pLDDT, window mean/min, low-\nconfidence distance, local PAE", ORANGE),
             ("Geometry  (geo_)", "RSA (Shrake-Rupley), CB burial,\nhalf-sphere exposure, SS proxy", ORANGE),
             ("Contact graph  (graph_)", "degree, closeness, neighbour\nhydropathy / charge / pLDDT", ORANGE),
             ("Substitution  (sub_)", "BLOSUM62, d-hydropathy, d-volume,\nd-charge, Pro/Gly/Cys flags", ORANGE),
             ("Protein context  (prot_)", "length, disordered fraction,\nrelative position", ORANGE)]
    for i, (t, s, c) in enumerate(feats):
        y = 70 - i * 9.4
        box(ax, 34, y, 17.5, 8.6, f"{t}\n{s}", "white", c, 7.4)
    # 4 learners
    for i, (t, c) in enumerate([("Logistic regression\n(L2, balanced)", PURPLE), ("Random forest\n(600 trees)", PURPLE), ("Extra-Trees\n(600 trees)", PURPLE),
                                ("Hist. gradient\nboosting", PURPLE), ("MLP (64-32)\nearly stopping", PURPLE)]):
        box(ax, 56, 70 - i * 9.4, 10.5, 8.2, t, "white", c, 7.8)
    # 5 stack
    box(ax, 71, 66, 11, 13, "Meta-learner\nlogistic regression\non logit(OOF)", "white", GREEN, 8)
    box(ax, 71, 50, 11, 12.5, "Isotonic\ncalibration", "white", GREEN, 8.5)
    box(ax, 71, 31, 11, 15, "Mondrian\nconformal sets\ncoverage 1-alpha\nper class", "white", GREEN, 8)
    # 6 outputs
    box(ax, 86.5, 66, 11.5, 13, "Calibrated\nP(pathogenic)", "white", RED, 8.5)
    box(ax, 86.5, 50, 11.5, 12.5, "Prediction set\n{B}  {P}  {B,P}", "white", RED, 8.5)
    box(ax, 86.5, 31, 11.5, 15, "Explanations:\ngrouped permutation\nimportance +\nablations", "white", RED, 8)
    # arrows between columns
    for xa, xb in [(15.5, 18.0), (30.5, 33.0), (52.5, 55.0), (67.5, 70.0), (83.0, 85.5)]:
        arrow(ax, (xa, 52.5), (xb, 52.5), lw=3, ms=18)
    # protein-grouped CV band
    ax.add_patch(FancyBboxPatch((1, 5), 98, 12.5, boxstyle="round,pad=0,rounding_size=1.5", fc="#FFF8E1", ec="#B7950B", lw=1.8))
    ax.text(50, 14.0, "Protein-grouped nested cross-validation  (StratifiedGroupKFold, 5 outer folds x 3 repeats; 5 inner folds for out-of-fold level-0 predictions)",
            ha="center", fontsize=10, fontweight="bold", color="#7D6608")
    ax.text(50, 9.0, "No protein ever appears in both training and test data  |  cluster bootstrap over proteins for 95% CIs  |  baselines: pLDDT-only, BLOSUM62-only, single learners",
            ha="center", fontsize=9, color="#4D3F05")
    ax.text(50, 20, "", ha="center")
    fig.savefig(f"{OUT}/fig1_block_diagram.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


# =============================================================== Figure 2: flowchart
def fig_flow():
    fig, ax = canvas(14, 11, "Study flowchart: from AlphaFold DB to calibrated pathogenicity predictions")
    W = 24
    def step(x, y, t, fc=LBLUE, ec=BLUE, w=W, h=7.2, fs=8.6):
        box(ax, x - w / 2, y - h / 2, w, h, t, fc, ec, fs)
    # terminators
    box(ax, 24-11, 89, 22, 5.2, "START  disease protein set", NAVY, NAVY, 9, tc="white", bold=True, r=2.5)
    # left column: data
    xL, xR = 24, 76
    ys = [80, 70.5, 60, 49, 38.5, 28, 17.5]
    step(xL, 80, "Download UniProt humsavar\n(variant classes) + AlphaFold DB\nAPI metadata", LBLUE, BLUE)
    step(xL, 70.5, "Keep LP/P (y=1) and LB/B (y=0);\ndrop US and duplicate variants", LBLUE, BLUE)
    diamond(ax, xL, 59, 27, 10, "protein has\n>= 10 labelled\nvariants?", "#FFF3CD", "#B7950B")
    step(xL, 47, "Fetch AFDB model (PDB) + PAE JSON;\nrecord version + SHA-256", LBLUE, BLUE)
    diamond(ax, xL, 36, 27, 10, "model <= 2700 aa and\nreference residue\nmatches?", "#FFF3CD", "#B7950B")
    step(xL, 24.5, "Per-residue features: pLDDT, PAE,\nSASA/RSA, burial, HSE, SS proxy,\ncontact-graph, neighbourhood chemistry", LORANGE, ORANGE, h=8.6)
    step(xL, 12, "Add substitution + protein-level\nfeatures -> feature matrix X, labels y,\ngroups = UniProt accession", LORANGE, ORANGE, h=8.6)
    # right column: modelling
    step(xR, 80, "Protein-grouped outer split\nStratifiedGroupKFold (5 folds x 3 repeats)", LPURPLE, PURPLE)
    step(xR, 70, "Inner grouped 5-fold: out-of-fold\nprobabilities from 5 level-0 learners", LPURPLE, PURPLE)
    step(xR, 60, "Meta-learner (LR on logits) ->\nisotonic calibration", LGREEN, GREEN)
    step(xR, 50, "Mondrian conformal quantiles +\nMCC-optimal threshold from OOF scores", LGREEN, GREEN)
    step(xR, 40, "Refit level-0 on full training fold;\npredict held-out proteins", LGREEN, GREEN)
    step(xR, 29.5, "Evaluate: AUROC, AUPRC, MCC, Brier, ECE,\nconformal coverage / set size, pLDDT bands", LRED, RED, h=8.2)
    step(xR, 19, "Ablations, grouped permutation importance,\ncluster-bootstrap CIs and paired tests", LRED, RED, h=8.2)
    box(ax, xR - 11, 7.2, 22, 5.2, "END  reported results", NAVY, NAVY, 9, tc="white", bold=True, r=2.5)
    # arrows left column
    arrow(ax, (xL, 88.8), (xL, 83.7)); arrow(ax, (xL, 76.4), (xL, 74.1)); arrow(ax, (xL, 66.9), (xL, 64.0))
    arrow(ax, (xL, 54.0), (xL, 50.7)); arrow(ax, (xL, 43.4), (xL, 41.0)); arrow(ax, (xL, 31.0), (xL, 28.9)); arrow(ax, (xL, 20.2), (xL, 16.3))
    ax.text(xL + 1.0, 52.1, "yes", fontsize=8.5, color=GREEN, fontweight="bold"); ax.text(xL + 1.0, 41.2, "yes", fontsize=8.5, color=GREEN, fontweight="bold")
    # 'no' exits
    for yy, lab in [(59, "exclude protein"), (36, "drop variant /\nskip protein")]:
        arrow(ax, (xL + 13.5, yy), (xL + 22.5, yy), color=RED)
        ax.text(xL + 14.2, yy + 1.6, "no", fontsize=8.5, color=RED, fontweight="bold")
        box(ax, xL + 22.5, yy - 3.4, 9.5, 6.8, lab, LRED, RED, 7.4)
    # connector: left column -> right column via free gap
    ax.plot([xL + 12, 60], [12, 12], color="#34495E", lw=2.0); ax.plot([60, 60], [12, 80], color="#34495E", lw=2.0)
    arrow(ax, (60, 80), (xR - 12, 80), lw=2.0)
    for a, b in [(76.4, 73.6), (66.4, 63.6), (56.4, 53.6), (46.4, 43.6), (36.4, 33.6), (25.4, 23.1)]:
        arrow(ax, (xR, a + 0.4 - 0.0), (xR, b + 0.0))
    arrow(ax, (xR, 14.9), (xR, 12.4))
    ax.text(50, 3, "Repeat for every outer fold and repeat; predictions are averaged per variant across repeats before bootstrap inference.",
            ha="center", fontsize=8.8, style="italic", color=GREY)
    fig.savefig(f"{OUT}/fig2_flowchart.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


# =============================================================== Figure 3: nested CV + stacking schematic
def fig_nested():
    fig, ax = canvas(14, 7.4, "Leakage-safe nested validation and stacked-ensemble architecture")
    ax.text(3, 88, "A  Outer split by protein", fontsize=11, fontweight="bold", color=NAVY)
    colors = [LBLUE, LTEAL, LORANGE, LPURPLE, LGREEN]
    for i in range(5):
        is_test = i == 4
        box(ax, 3 + i * 8.4, 74, 8, 9, f"Fold {i + 1}\n{'TEST' if is_test else 'train'}", "#F5B7B1" if is_test else colors[i], RED if is_test else GREY, 8.5, bold=is_test)
    ax.text(3, 70.5, "proteins (not variants) are assigned to folds", fontsize=8.5, style="italic", color=GREY)
    ax.text(3, 61, "B  Inner grouped 5-fold on training proteins", fontsize=11, fontweight="bold", color=NAVY)
    for i in range(5):
        box(ax, 3 + i * 8.4, 47, 8, 9, f"inner {i + 1}\n{'OOF' if i == 0 else 'fit'}", "#FDEBD0" if i == 0 else "#EAEDED", ORANGE if i == 0 else GREY, 8.5)
    ax.text(3, 43.5, "each learner predicts the held-out inner fold -> matrix Z (n x 5)", fontsize=8.5, style="italic", color=GREY)
    arrow(ax, (33, 73.5), (33, 57.5), color=GREY)
    # learners
    ax.text(50, 88, "C  Stacked ensemble", fontsize=11, fontweight="bold", color=NAVY)
    names = ["LR", "RF", "ET", "HGB", "MLP"]
    for i, n in enumerate(names):
        box(ax, 50, 78 - i * 8.2, 11, 6.6, n, LPURPLE, PURPLE, 9.5, bold=True)
        arrow(ax, (61.2, 81.3 - i * 8.2), (68, 62.5), color=PURPLE, lw=1.2, ms=9)
    box(ax, 68, 54, 13, 17, "Meta-learner\nLR on logit(Z)\n\n(protein-grouped\nOOF inputs)", LGREEN, GREEN, 8.8)
    arrow(ax, (81.2, 62.5), (84, 62.5), lw=2.4)
    box(ax, 84, 56.5, 14, 12, "Isotonic\ncalibration", LGREEN, GREEN, 9)
    arrow(ax, (91, 56.3), (91, 47.5), lw=2.4)
    box(ax, 84, 31, 14, 16, "Mondrian\nconformal\nquantiles\n(per class)", LRED, RED, 9)
    arrow(ax, (84, 39), (76.5, 39), lw=2.4)
    box(ax, 55, 25, 21.5, 15, "TEST proteins ->\ncalibrated P(pathogenic)\n+ prediction set\n{benign} / {pathogenic} / {both}", "#FFF8E1", "#B7950B", 8.8)
    ax.text(50, 17, "D  Statistical protocol", fontsize=11, fontweight="bold", color=NAVY)
    ax.text(50, 12, "protein-cluster bootstrap (1000x) for 95% CIs and paired AUROC differences;\nfeature-group ablations; grouped permutation importance; pLDDT-stratified performance",
            fontsize=8.8, va="top", color="#2C3E50", linespacing=1.4)
    ax.text(3, 28, "Why this design?", fontsize=10.5, fontweight="bold", color=RED)
    ax.text(3, 23.5, "1. Variants of one protein share structure and\n    labels, so random splits inflate accuracy.\n2. Meta-learner sees only out-of-fold scores,\n    avoiding stacking leakage.\n3. Calibration + conformal sets turn scores into\n    decision-ready uncertainty.",
            fontsize=8.8, va="top", color="#2C3E50", linespacing=1.4)
    fig.savefig(f"{OUT}/fig3_nested_stacking.png", dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    fig_block(); fig_flow(); fig_nested()
    print("diagrams written to", OUT)
