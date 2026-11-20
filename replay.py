"""Regenerate the plotted points of Figures 5, 6 and 7 of the paper with NumPy's seeded normal generator.

Paper: "DyVarMap: Integrating Conformational Dynamics and Interpretable Machine Learning for
Cancer-Associated Missense Variant Classification in FGFR2", Bioengineering 13(1), 126 (2026).
https://doi.org/10.3390/bioengineering13010126

The published values are the sigma1 / sigma2 coordinates of the dots of three scatter plots, read from the
vector graphics of the article PDF by extract_figure_points.py (CSV next to this script). They are
regenerated with np.random.RandomState(seed).normal(mean, sd, n), one call for sigma1 and then one for
sigma2 per cloud, the clouds drawn one after the other:

    Figure 5 (seed 42)   WT, Benign, Pathogenic (two clouds)        stream positions 0-15359
    Figure 6 (seed 2024) panel A pathogenic, panel D pathogenic,    positions 0-7679, 7680-15359,
                         panel C benign; panel B WT is a fresh      15360-20479; B: 0-2559
                         seed 2024
    Figure 7             the 7680 points of Figure 5, coloured by cluster (each dot is matched to the
                         generated point it is closest to; the match must be one-to-one)

A dot position in a PDF has no printed digits: coordinates are stored to about 0.001 pt, and the axis
calibration from the printed tick marks adds a little more. The comparison therefore uses a tolerance of
TOL = 5e-5 axis units (about 0.002 pt; the dot itself is 1-2 pt wide) instead of a printed rounding
step. The means and standard deviations are the round numbers listed at the top of this file: a least-squares fit of each
cloud against the stream gives them to 4-5 decimals (see checks.py).

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Bioengineering-2026-PMC12838164-10.3390--bioengineering13010126-fgfr2-latent-embedding-plots.csv"
TOL = 5e-5  # axis units; see the docstring

# (name, mean1, sd1, mean2, sd2, n): sigma1 ~ normal(mean1, sd1, n), then sigma2 ~ normal(mean2, sd2, n)
WT5 = ("WT", 0.00, 0.06, 0.00, 0.06, 1280)
BENIGN5 = ("Benign", 0.16, 0.09, 0.11, 0.09, 2560)
PATH5 = [("Pathogenic 1", 0.52, 0.10, -0.18, 0.10, 1920), ("Pathogenic 2", 0.70, 0.20, 0.44, 0.15, 1920)]
PATH6 = [("Pathogenic 1", 1.00, 0.32, 0.80, 0.22, 2112), ("Pathogenic 2", 1.50, 0.17, 0.12, 0.13, 1728)]
BENIGN6 = ("Benign", 0.35, 0.19, 0.18, 0.16, 2560)
WT6 = ("WT", 0.00, 0.14, 0.00, 0.14, 1280)


def clouds(rng, spec):
    """Draw the clouds of `spec` in order; returns [(name, n x 2 array)]."""
    out = []
    for name, m1, s1, m2, s2, n in spec:
        s1_vals = rng.normal(m1, s1, n)
        s2_vals = rng.normal(m2, s2, n)
        out.append((name, np.column_stack([s1_vals, s2_vals])))
    return out


def generate():
    """Generated points of every plotted panel: {(figure, panel): [(cloud name, array)]}."""
    gen = {}
    rng = np.random.RandomState(42)
    gen[("Figure 5", "-")] = clouds(rng, [WT5, BENIGN5] + PATH5)
    rng = np.random.RandomState(2024)
    gen[("Figure 6", "A")] = clouds(rng, PATH6)       # stream positions 0-7679
    gen[("Figure 6", "D")] = clouds(rng, PATH6)       # 7680-15359
    gen[("Figure 6", "C")] = clouds(rng, [BENIGN6])   # 15360-20479
    rng = np.random.RandomState(2024)
    gen[("Figure 6", "B")] = clouds(rng, [WT6])       # a fresh seed: 0-2559
    return gen


def flat(clouds_):
    """Rows of one panel: (cloud name, index within the cloud, sigma1, sigma2) in drawing order."""
    rows = []
    for name, arr in clouds_:
        rows += [(name, i, float(a), float(b)) for i, (a, b) in enumerate(arr)]
    return rows


def match_figure7(gen5, pub7):
    """One-to-one nearest generated point (Chebyshev distance) of each Figure 7 dot."""
    pts = np.array([[r[2], r[3]] for r in flat(gen5)])
    best = np.empty(len(pub7), dtype=int)
    for i in range(0, len(pub7), 512):
        d = np.abs(pub7[i:i + 512, None, :] - pts[None, :, :]).max(axis=2)
        best[i:i + 512] = d.argmin(axis=1)
    return best


def main():
    if not DATA.exists():
        sys.exit(f"missing {DATA.name}: run extract_figure_points.py (needs the PDF in sources/) or use the committed CSV")
    pub = {}
    for r in csv.DictReader(open(DATA, encoding="utf-8")):
        pub.setdefault((r["figure"], r["panel"]), []).append((float(r["sigma1"]), float(r["sigma2"])))
    gen = generate()

    out, n_ok, n_all, worst = [], 0, 0, {}

    def add(fig, panel, dot, cloud, draw, p, g):
        nonlocal n_ok, n_all
        row = {"figure": fig, "panel": panel, "dot": dot, "cloud": cloud, "draw": draw}
        for k, (pv, gv) in enumerate(zip(p, g), 1):
            d = pv - gv
            row[f"sigma{k}_published"] = repr(pv)
            row[f"sigma{k}_generated"] = repr(gv)
            row[f"sigma{k}_diff"] = "0" if d == 0 else f"{d:.2e}"
            n_all += 1
            n_ok += abs(d) <= TOL
            worst[fig] = max(worst.get(fig, 0.0), abs(d))
        out.append(row)

    for (fig, panel), cl in gen.items():
        rows = flat(cl)
        p = pub[(fig, panel)]
        assert len(rows) == len(p), (fig, panel, len(rows), len(p))
        for i, ((name, j, g1, g2), (p1, p2)) in enumerate(zip(rows, p), 1):
            add(fig, panel, i, name, j, (p1, p2), (g1, g2))
    # Figure 7: the points of Figure 5, matched one-to-one
    rows5 = flat(gen[("Figure 5", "-")])
    p7 = np.array(pub[("Figure 7", "-")])
    best = match_figure7(gen[("Figure 5", "-")], p7)
    unique = len(set(best.tolist())) == len(best)
    for i, (k, (p1, p2)) in enumerate(zip(best, p7), 1):
        name, j, g1, g2 = rows5[k]
        add("Figure 7", "-", i, name, j, (float(p1), float(p2)), (g1, g2))

    cols = ["figure", "panel", "dot", "cloud", "draw"] + [f"sigma{k}_{s}" for k in (1, 2) for s in ("published", "generated", "diff")]
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)

    for fig in ("Figure 5", "Figure 6", "Figure 7"):
        k = sum(1 for r in out if r["figure"] == fig)
        print(f"{fig}: {k} dots, largest |published - generated| = {worst[fig]:.2e}")
    print(f"Figure 7: matched to {len(set(best.tolist()))} different generated points ({'one-to-one' if unique else 'NOT one-to-one'})")
    print(f"{n_ok} of {n_all} plotted sigma values reproduced within {TOL:g} axis units")
    sys.exit(0 if (n_ok == n_all and unique) else 1)


if __name__ == "__main__":
    main()
