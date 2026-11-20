"""Read the plotted dots of the SPIB latent-embedding scatter plots (Figures 5, 6 and 7) out of the
article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--bioengineering13010126.pdf (open access, not redistributed with this repository).
Writes the two CSV files that the other scripts of this repository read:

  axes.csv     the tick marks used to calibrate each panel (PDF coordinate and tick label)
  <name>.csv   one row per plotted dot: figure, PDF page, panel, colour, dot number within the
               panel (the order in which the PDF draws the dots), PDF x and y coordinates (pt) and the
               sigma1 / sigma2 values read off the axes

How it works: every dot is a small filled circle (four Bezier curves); its centre is the centre of its
bounding box. Each axis is calibrated from its tick marks (short black line next to a numeric label):
value = a + b * coordinate, fitted by least squares over the ticks (the largest tick residual is printed).
The minus signs of the tick labels are drawn as small rectangles that the text layer does not return, so
the sign of a label is taken from its position before the zero tick. Legend and cluster-centre marks
(larger circles or stars) are not exported.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--bioengineering13010126.pdf"
NAME = "Bioengineering-2026-PMC12838164-10.3390--bioengineering13010126-fgfr2-latent-embedding-plots"
OUT = HERE / f"{NAME}.csv"
AXES = HERE / "axes.csv"

# page -> (figure label, dot diameters in pt that belong to the plot)
PAGES = {12: ("Figure 5", (1.72,)), 13: ("Figure 6", (0.96, 1.15)), 14: ("Figure 7", (1.15,))}


def tick_marks(page):
    """Black tick lines: ('v', x, y) for ticks of a horizontal axis, ('h', x, y) for a vertical one."""
    out = []
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        r, its = d["rect"], d["items"]
        if (d["type"] in ("fs", "s") and len(its) == 1 and its[0][0] == "l" and (r.width == 0 or r.height == 0)
                and 0 < r.width + r.height < 4 and d.get("color") == (0.0, 0.0, 0.0)):
            out.append(("v" if r.width == 0 else "h", r.x0, r.y0))
    return out


def label_of(words, kind, x, y):
    """Numeric label of a tick: below a vertical tick, left of a horizontal one."""
    for w in words:
        if kind == "v" and abs((w[0] + w[2]) / 2 - x) < 4 and 0 < w[1] - y < 14:
            return w[4]
        if kind == "h" and abs((w[1] + w[3]) / 2 - y) < 4 and 0 < x - w[2] < 14:
            return w[4]
    return None


def axes_of(page):
    """Calibrated axes of a page: list of dicts with kind, position, ticks and the fit value = a + b * pt."""
    words = page.get_text("words")
    ticks = tick_marks(page)
    groups = {}
    for kind, x, y in ticks:
        lab = label_of(words, kind, x, y)
        if lab is None:
            continue  # colour-bar ticks have their label on the other side
        groups.setdefault((kind, round(y if kind == "v" else x)), []).append((x if kind == "v" else y, lab))
    axes = []
    runs = []
    for (kind, pos), pts in groups.items():
        pts.sort()
        gaps = np.diff([p[0] for p in pts])
        cut = [0] + [i + 1 for i, g in enumerate(gaps) if g > 1.6 * np.median(gaps)] + [len(pts)]
        runs += [(kind, pos, pts[a:b]) for a, b in zip(cut, cut[1:])]  # two panels can share one tick row
    for kind, pos, pts in runs:
        if len(pts) < 4:
            continue
        mags = np.array([float(p[1]) for p in pts])
        coord = np.array([p[0] for p in pts])
        # vertical axes run upwards: the data value grows as the PDF y shrinks
        order = np.argsort(coord if kind == "v" else -coord)
        mags, coord = mags[order], coord[order]
        z = int(np.argmin(mags))
        vals = mags.copy()
        vals[:z] *= -1
        b, a = np.polyfit(coord, vals, 1)
        resid = float(np.abs(a + b * coord - vals).max())
        axes.append({"kind": kind, "pos": float(pos), "coord": coord, "vals": vals,
                     "a": a, "b": b, "resid": resid})
    return axes


def panels_of(axes):
    """Pair each horizontal-axis tick group (kind 'v') with the vertical-axis group on its left."""
    xs = [a for a in axes if a["kind"] == "v"]
    ys = [a for a in axes if a["kind"] == "h"]
    panels = []
    for xa in sorted(xs, key=lambda a: (round(a["pos"]), a["coord"].min())):
        cand = [ya for ya in ys if ya["pos"] < xa["coord"].min() and ya["coord"].max() <= xa["pos"] + 10
                and ya["coord"].min() > xa["pos"] - 400 and xa["pos"] - ya["coord"].max() < 12]
        ya = max(cand, key=lambda a: a["pos"])
        panels.append({"x": xa, "y": ya})
    return panels


def dots_of(page, sizes):
    out, order = [], 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        order += 1
        r = d["rect"]
        if (d["type"] in ("f", "fs") and d["items"][0][0] == "c" and d.get("fill")
                and any(abs(r.width - s) < 0.02 and abs(r.height - s) < 0.02 for s in sizes)):
            out.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2,
                        "fill": tuple(round(float(v), 2) for v in d["fill"])})
    return out


def longest_run(dots):
    """The dots drawn one directly after the other (consecutive drawing numbers): the plotted data."""
    runs, cur = [], [dots[0]]
    for a, b in zip(dots, dots[1:]):
        if b["order"] == a["order"] + 1:
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    return max(runs, key=len)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    rows, axrows = [], []
    for pno, (fig, sizes) in PAGES.items():
        page = doc[pno - 1]
        panels = panels_of(axes_of(page))
        dots = dots_of(page, sizes)
        for k, p in enumerate(panels):
            xa, ya = p["x"], p["y"]
            sp = float(np.median(np.diff(xa["coord"])))
            x0, x1 = ya["pos"], float(xa["coord"].max()) + sp
            y0, y1 = float(ya["coord"].min()) - 2 * sp, xa["pos"] + 2
            p["name"] = "-" if len(panels) == 1 else "ABCD"[k]
            inside = [d for d in dots if x0 <= d["x"] <= x1 and y0 <= d["y"] <= y1]
            p["dots"] = longest_run(inside)  # a legend key is a dot drawn after the axis label glyphs
            print(f"{fig} panel {p['name']}: sigma1 = {xa['a']:.6f} + {xa['b']:.7f} * x_pt (tick residual "
                  f"{xa['resid']:.1e}); sigma2 = {ya['a']:.6f} + {ya['b']:.7f} * y_pt (tick residual "
                  f"{ya['resid']:.1e}); {len(p['dots'])} dots")
            for ax, nm in ((xa, "sigma1"), (ya, "sigma2")):
                for c, v in zip(ax["coord"], ax["vals"]):
                    axrows.append({"figure": fig, "page": pno, "panel": p["name"], "axis": nm,
                                   "tick_pt": f"{c:.3f}", "tick_label": f"{v:g}"})
            for i, d in enumerate(p["dots"], 1):
                rows.append({"figure": fig, "page": pno, "panel": p["name"], "fill": "%.2f/%.2f/%.2f" % d["fill"],
                             "dot": i, "draw_order": d["order"], "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}",
                             "sigma1": repr(float(xa["a"] + xa["b"] * d["x"])),
                             "sigma2": repr(float(ya["a"] + ya["b"] * d["y"]))})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axrows[0]))
        w.writeheader()
        w.writerows(axrows)
    print(f"wrote {OUT.name}: {len(rows)} dots; wrote {AXES.name}")


if __name__ == "__main__":
    main()
