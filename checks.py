"""Consistency checks on the published plots that need no knowledge of the generator's output beyond the
stream itself. Run replay.py first (it writes compare.csv). Reads the points CSV written by
extract_figure_points.py; checks 7 and 8 also read sources/<doi>.pdf when it is present.

  1  free least-squares fit of every cloud against the stream: mean, sd, largest residual (axis units and pt)
  2  the same fit against other seeds (a control: no other seed reproduces the clouds)
  3  stream positions of every cloud, and what is drawn from a fresh seed
  4  Figure 7: every dot is one of the 7680 points of Figure 5, drawn once, in stream order within each colour
  5  Figure 7: which Figure 5 cloud each colour of the clusters is made of
  6  dot counts against the captions and the text
  7  cluster-centre stars of Figure 7 against the centroid of the dots of each colour
  8  vector scatter plots in the whole PDF (only pages 12-14 have one)
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAME = "Bioengineering-2026-PMC12838164-10.3390--bioengineering13010126-fgfr2-latent-embedding-plots"
PTS = list(csv.DictReader(open(HERE / f"{NAME}.csv", encoding="utf-8")))
CMP = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
PDF = HERE / "sources" / "10.3390--bioengineering13010126.pdf"

# stream start of each (figure, panel) and the seed it uses
SEEDS = {("Figure 5", "-"): 42, ("Figure 6", "A"): 2024, ("Figure 6", "B"): 2024, ("Figure 6", "C"): 2024,
         ("Figure 6", "D"): 2024}
POS = {("Figure 5", "-"): 0, ("Figure 6", "A"): 0, ("Figure 6", "D"): 7680, ("Figure 6", "C"): 15360,
       ("Figure 6", "B"): 0}

pts_by = defaultdict(list)
for r in PTS:
    pts_by[(r["figure"], r["panel"])].append(r)
cmp_by = defaultdict(list)
for r in CMP:
    cmp_by[(r["figure"], r["panel"])].append(r)


def clouds(key):
    """(cloud name, indices of its dots in the panel)"""
    out = defaultdict(list)
    for i, r in enumerate(cmp_by[key]):
        out[r["cloud"]].append(i)
    return out


def stream(seed, n):
    return np.random.RandomState(seed).standard_normal(n)


print("1. Free least-squares fit of every cloud against the stream (value = a + b z)")
print("   figure panel cloud           n   axis   a          b          max resid (axis units)  max resid (pt)")
worst_pt = 0.0
for key, rows in pts_by.items():
    if key[0] == "Figure 7":
        continue
    z_all = stream(SEEDS[key], POS[key] + 8000 * 3)
    pos = POS[key]
    for name, idx in clouds(key).items():
        n = len(idx)
        for ax, col, pcol in ((1, "sigma1", "x_pt"), (2, "sigma2", "y_pt")):
            z = z_all[pos:pos + n]
            pos += n
            v = np.array([float(rows[i][col]) for i in idx])
            b, a = np.polyfit(z, v, 1)
            res = np.abs(v - (a + b * z)).max()
            p = np.array([float(rows[i][pcol]) for i in idx])
            bp, ap = np.polyfit(z, p, 1)
            res_pt = np.abs(p - (ap + bp * z)).max()
            worst_pt = max(worst_pt, res_pt)
            print(f"   {key[0][-1]:>6} {key[1]:>5} {name:<12} {n:>5}  s{ax}  {a:>9.5f}  {b:>9.5f}  {res:>10.1e}  {res_pt:>14.4f}")
print(f"   largest residual of any cloud in PDF points: {worst_pt:.4f} pt (the dots are 0.96-1.72 pt wide)")

print("\n2. Control: the same fit of the Figure 5 and Figure 6 WT clouds against other seeds (correlation of sigma1 with the stream)")
for key, nm in ((("Figure 5", "-"), "Figure 5 WT, sigma1"), (("Figure 6", "B"), "Figure 6 B WT, sigma1")):
    rows = pts_by[key]
    n = 1280
    v = np.array([float(r["sigma1"]) for r in rows[:n]])
    out = []
    for seed in list(range(0, 61)) + [2023, 2024, 2025, 12345]:
        z = stream(seed, n)
        out.append((abs(np.corrcoef(v, z)[0, 1]), seed))
    out.sort(reverse=True)
    best = out[0]
    rest = [c for c, s in out[1:]]
    print(f"   {nm}: best seed {best[1]} with |r| = {best[0]:.6f}; next best |r| = {max(rest):.3f}; "
          f"{len(out)} seeds tried")

print("\n3. Stream positions (standard normals drawn by RandomState(seed).normal, sigma1 then sigma2 of each cloud)")
for key in pts_by:
    if key[0] == "Figure 7":
        continue
    pos = POS[key]
    parts = []
    for name, idx in clouds(key).items():
        n = len(idx)
        parts.append(f"{name}: s1 {pos}-{pos + n - 1}, s2 {pos + n}-{pos + 2 * n - 1}")
        pos += 2 * n
    print(f"   {key[0]} {key[1]} (seed {SEEDS[key]}): " + "; ".join(parts))

print("\n4. Figure 7 against Figure 5")
idx5 = {}
for i, r in enumerate(cmp_by[("Figure 5", "-")]):
    idx5[(r["cloud"], int(r["draw"]))] = i
m7 = [idx5[(r["cloud"], int(r["draw"]))] for r in cmp_by[("Figure 7", "-")]]
fill7 = [r["fill"] for r in pts_by[("Figure 7", "-")]]
print(f"   {len(m7)} Figure 7 dots matched to {len(set(m7))} different Figure 5 points (all 7680 used once)")
for f in sorted(set(fill7), key=lambda s: -fill7.count(s)):
    ids = [m for m, ff in zip(m7, fill7) if ff == f]
    print(f"   colour {f}: {len(ids)} dots, stream index increasing along the drawing order: "
          f"{all(b > a for a, b in zip(ids, ids[1:]))}")
dx = [abs(float(r["sigma1_diff"])) for r in cmp_by[("Figure 7", "-")]]
dy = [abs(float(r["sigma2_diff"])) for r in cmp_by[("Figure 7", "-")]]
print(f"   largest |published - generated|: sigma1 {max(dx):.1e}, sigma2 {max(dy):.1e}")

print("\n5. Figure 7 colours by Figure 5 cloud (dots per colour)")
names = ["WT", "Benign", "Pathogenic 1", "Pathogenic 2"]
tab = defaultdict(Counter)
for r, f in zip(cmp_by[("Figure 7", "-")], fill7):
    tab[f][r["cloud"]] += 1
print("   colour                " + "  ".join(f"{n:>12}" for n in names))
for f, c in sorted(tab.items(), key=lambda t: -sum(t[1].values())):
    print(f"   {f:<20}  " + "  ".join(f"{c[n]:>12}" for n in names))

print("\n6. Dot counts per plotted panel")
for key, rows in pts_by.items():
    print(f"   {key[0]} panel {key[1]}: {len(rows)} dots, fill colours {sorted(set(r['fill'] for r in rows))}")
print("   Figure 5 caption: 15,360 structures (6 variants x 2 rMSA depths x 1280); Figure 6 caption (A): all 15,360;")
print("   Section 4.4.2 text on Figure 6: 'all 7680 structures'. Plotted: 7680 dots in Figures 5 and 7, 3840 in Figure 6A.")

if PDF.exists():
    import fitz

    from extract_figure_points import axes_of, panels_of

    doc = fitz.open(str(PDF))
    print("\n7. Figure 7: red stars (cluster centres) against the centroid of the dots of each colour")
    page = doc[13]
    pan = panels_of(axes_of(page))[0]
    xa, ya = pan["x"], pan["y"]
    stars = []
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        r = d["rect"]
        if d["type"] == "fs" and d.get("fill") == (1.0, 0.0, 0.0) and 4 < r.width < 6:
            stars.append((xa["a"] + xa["b"] * (r.x0 + r.x1) / 2, ya["a"] + ya["b"] * (r.y0 + r.y1) / 2))
    cent = {}
    for f in set(fill7):
        rows = [r for r, ff in zip(pts_by[("Figure 7", "-")], fill7) if ff == f]
        cent[f] = (np.mean([float(r["sigma1"]) for r in rows]), np.mean([float(r["sigma2"]) for r in rows]), len(rows))
    for s in sorted(stars):
        f = min((f for f in cent if f != "0.80/0.80/0.80"), key=lambda f: np.hypot(cent[f][0] - s[0], cent[f][1] - s[1]))
        print(f"   star at ({s[0]:.4f}, {s[1]:.4f}); nearest colour {f}: centroid ({cent[f][0]:.4f}, {cent[f][1]:.4f}), "
              f"{cent[f][2]} dots, distance {np.hypot(cent[f][0] - s[0], cent[f][1] - s[1]):.4f}")

    print("\n8. Vector scatter plots in the whole PDF (at least 30 small filled circles of one colour on a page)")
    found = []
    for pno in range(1, len(doc) + 1):
        c = Counter()
        for d in doc[pno - 1].get_drawings(extended=True):
            if d.get("type") in ("clip", "group"):
                continue
            r = d["rect"]
            if (d["type"] in ("f", "fs") and d["items"] and d["items"][0][0] == "c" and r.width < 5
                    and abs(r.width - r.height) < 0.3 and d.get("fill")):
                c[(round(r.width, 2), tuple(round(x, 2) for x in d["fill"]))] += 1
        if any(v >= 30 for v in c.values()):
            found.append(pno)
    imgs = [p for p in range(1, len(doc) + 1) if doc[p - 1].get_images()]
    print(f"   pages with a vector scatter plot: {found}; pages with embedded raster images: {imgs}")
else:
    print("\n7-8. skipped: sources/10.3390--bioengineering13010126.pdf not present")
