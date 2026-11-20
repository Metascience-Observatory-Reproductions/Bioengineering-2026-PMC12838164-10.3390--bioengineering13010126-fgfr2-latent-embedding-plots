"""Overlay the generated values on Figures 5, 6 and 7 of the article PDF.

For each figure: left, the figure as published; right, the same figure with
  - a red ring around every plotted dot that replay.py reproduces,
  - a black + at the generated (sigma1, sigma2) of that dot (converted to PDF points with the axis calibration
    of the panel, which is recovered here by regressing the published sigma values on the PDF coordinates),
  - a grey ring around every extracted dot that is not reproduced (there are none),
  - a label on each reproduced cloud with its stream positions and constants.

Writes overlays/figure_5_overlay.png, figure_6_overlay.png, figure_7_overlay.png and two close-ups
(figure_5_zoom_pathogenic2.png, figure_6_zoom_panel_B.png). Needs PyMuPDF, NumPy and matplotlib;
run extract_figure_points.py and replay.py first (they write the points CSV and compare.csv).
"""
import csv
from collections import defaultdict
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import replay  # noqa: E402  (the recipe constants; replay.py does not need the detector)

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--bioengineering13010126.pdf"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
TOL = replay.TOL
PAGE = {"Figure 5": 12, "Figure 6": 13, "Figure 7": 14}
RED = "#d62728"

# recipe of each cloud: figure -> panel -> cloud -> (seed, first stream position of the cloud)
SPECS = {
    "Figure 5": {"-": (42, 0, [replay.WT5, replay.BENIGN5] + replay.PATH5)},
    "Figure 6": {"A": (2024, 0, replay.PATH6), "D": (2024, 7680, replay.PATH6), "C": (2024, 15360, [replay.BENIGN6]),
                 "B": (2024, 0, [replay.WT6])},
    "Figure 7": {"-": (42, 0, [replay.WT5, replay.BENIGN5] + replay.PATH5)},
}
# label placement: (figure, panel, cloud) -> (sigma1, sigma2) of the label centre
LABEL_AT = {("Figure 5", "-", "WT"): (-0.02, -0.33), ("Figure 5", "-", "Benign"): (-0.02, -0.47),
            ("Figure 5", "-", "Pathogenic 1"): (1.18, -0.25), ("Figure 5", "-", "Pathogenic 2"): (1.18, -0.42)}
LABEL_AT.update({("Figure 7", ) + k[1:]: v for k, v in list(LABEL_AT.items())})


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def load():
    pts = defaultdict(list)
    for r in csv.DictReader(open(next(HERE.glob("Bioengineering-*.csv")), encoding="utf-8")):
        pts[(r["figure"], r["panel"])].append(r)
    cmp_ = defaultdict(list)
    for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")):
        cmp_[(r["figure"], r["panel"])].append(r)
    data = []
    for key, rows in pts.items():
        x = np.array([float(r["x_pt"]) for r in rows])
        y = np.array([float(r["y_pt"]) for r in rows])
        s1 = np.array([float(r["sigma1"]) for r in rows])
        s2 = np.array([float(r["sigma2"]) for r in rows])
        b1, a1 = np.polyfit(x, s1, 1)   # sigma1 = a1 + b1 * x_pt
        b2, a2 = np.polyfit(y, s2, 1)
        c = cmp_[key]
        g1 = np.array([float(r["sigma1_generated"]) for r in c])
        g2 = np.array([float(r["sigma2_generated"]) for r in c])
        d1 = np.array([abs(float(r["sigma1_diff"])) for r in c])
        d2 = np.array([abs(float(r["sigma2_diff"])) for r in c])
        data.append({"figure": key[0], "panel": key[1], "x": x, "y": y, "xg": (g1 - a1) / b1, "yg": (g2 - a2) / b2,
                     "cal": (a1, b1, a2, b2), "ok": (d1 <= TOL) & (d2 <= TOL), "cloud": np.array([r["cloud"] for r in c]),
                     "diff": np.maximum(d1, d2)})
    return data


def label_text(seed, pos, spec, name):
    for nm, m1, s1, m2, s2, n in spec:
        if nm == name:
            return (f"{name}: draws {pos}-{pos + n - 1} / {pos + n}-{pos + 2 * n - 1}\n"
                    f"s1 = {m1:g} + {s1:g} z,  s2 = {m2:g} + {s2:g} z")
        pos += 2 * n


def main():
    OUT.mkdir(exist_ok=True)
    data = load()
    doc = fitz.open(PDF)
    for fig in ("Figure 5", "Figure 6", "Figure 7"):
        panels = [p for p in data if p["figure"] == fig]
        page = doc[PAGE[fig] - 1]
        xs = np.concatenate([p["x"] for p in panels])
        ys = np.concatenate([p["y"] for p in panels])
        pad = {"Figure 5": (80, 100, 30, 45), "Figure 6": (45, 75, 25, 38), "Figure 7": (80, 100, 22, 45)}[fig]
        clip = fitz.Rect(max(xs.min() - pad[0], 0), max(ys.min() - pad[2], 0),
                         min(xs.max() + pad[1], page.rect.width), min(ys.max() + pad[3], page.rect.height))
        img = render(page, clip)
        ext = [clip.x0, clip.x1, clip.y1, clip.y0]
        n_all = sum(len(p["x"]) for p in panels)
        n_ok = sum(int(p["ok"].sum()) for p in panels)
        worst = max(p["diff"].max() for p in panels)

        w_in = 7.5 * (clip.width / max(clip.width, clip.height)) + 0.3
        h_in = 7.5 * (clip.height / max(clip.width, clip.height)) + (1.45 if fig == "Figure 6" else 0.9)
        fig_, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=140)
        for ax in axes:
            ax.imshow(img, extent=ext, interpolation="lanczos")
            ax.set_xlim(clip.x0, clip.x1)
            ax.set_ylim(clip.y1, clip.y0)
            ax.axis("off")
        gen_name = {"Figure 5": "NumPy RandomState(42).normal()", "Figure 6": "NumPy RandomState(2024).normal()",
                    "Figure 7": "the points of Figure 5 (RandomState(42).normal())"}[fig]
        axes[0].set_title(f"{fig} as published", fontsize=11)
        axes[1].set_title(f"{fig}: {n_ok} of {n_all} dots reproduced by {gen_name}", fontsize=10)
        ring = 10 if fig == "Figure 5" else 6
        ax = axes[1]
        for p in panels:
            ok = p["ok"]
            ax.scatter(p["x"][~ok], p["y"][~ok], s=ring, facecolors="none", edgecolors="0.55", linewidths=0.3)
            ax.scatter(p["x"][ok], p["y"][ok], s=ring, facecolors="none", edgecolors=RED, linewidths=0.25)
            ax.scatter(p["xg"][ok], p["yg"][ok], s=ring * 0.45, marker="+", color="black", linewidths=0.25)
        # cloud labels
        notes = []
        for p in panels:
            seed, pos, spec = SPECS[fig][p["panel"]]
            for nm, *_ in spec:
                lab = label_text(seed, pos, spec, nm)
                if fig == "Figure 6":
                    notes.append(f"panel {p['panel']}, seed {seed}: " + lab.replace("\n", "; "))
                    continue
                m = p["cloud"] == nm
                a1, b1, a2, b2 = p["cal"]
                s1, s2 = LABEL_AT[(fig, p["panel"], nm)]
                ax.annotate(lab, (p["x"][m].mean(), p["y"][m].mean()), xytext=((s1 - a1) / b1, (s2 - a2) / b2),
                            fontsize=5.5, color=RED, ha="center", va="center",
                            arrowprops=dict(arrowstyle="-", color=RED, lw=0.4),
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.4, alpha=0.92))
        if notes:   # Figure 6: four small panels, so the labels are listed under the figure
            fig_.text(0.5, 0.185, "\n".join(notes), ha="center", va="top", fontsize=6.2, color=RED)
        handles = [
            Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
            Line2D([], [], ls="", marker="+", color="black", label="generated value"),
            Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced (none)"),
        ]
        fig_.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig_.text(0.5, 0.045, f"largest |published - generated| in this figure: {worst:.1e} axis units",
                  ha="center", fontsize=7.5, color="0.3")
        fig_.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.2 if fig == "Figure 6" else 0.1, wspace=0.03)
        fig_.savefig(OUT / f"{fig.lower().replace(' ', '_')}_overlay.png")
        plt.close(fig_)

    # close-ups: a sparse stretch of one cloud, where single dots and crosses can be told apart
    for fig, panel, cloud, name, title in (("Figure 5", "-", "Pathogenic 2", "figure_5_zoom_pathogenic2",
                                            "Figure 5, upper right of the second pathogenic cloud"),
                                           ("Figure 6", "B", "WT", "figure_6_zoom_panel_B",
                                            "Figure 6 panel B (WT), upper part of the cloud")):
        p = next(q for q in data if q["figure"] == fig and q["panel"] == panel)
        m = p["cloud"] == cloud
        if fig == "Figure 5":
            sel = m & (p["x"] > np.quantile(p["x"][m], 0.97)) & (p["y"] < np.quantile(p["y"][m], 0.5))
        else:
            sel = m & (p["y"] < np.quantile(p["y"][m], 0.03))
        cx, cy = np.median(p["x"][sel]), np.median(p["y"][sel])
        r = 14 if fig == "Figure 5" else 10
        zc = fitz.Rect(cx - r, cy - r, cx + r, cy + r)
        page = doc[PAGE[fig] - 1]
        zimg = render(page, zc)
        inbox = (np.abs(p["x"] - cx) < r) & (np.abs(p["y"] - cy) < r) & p["ok"]
        fz, axz = plt.subplots(figsize=(4.2, 4.2), dpi=200)
        axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
        axz.scatter(p["x"][inbox], p["y"][inbox], s=110, facecolors="none", edgecolors=RED, linewidths=0.8)
        axz.scatter(p["xg"][inbox], p["yg"][inbox], s=70, marker="+", color="black", linewidths=0.8)
        axz.set_xlim(zc.x0, zc.x1)
        axz.set_ylim(zc.y1, zc.y0)
        axz.axis("off")
        axz.set_title(f"{title}\nred ring = published dot, black + = generated value ({int(inbox.sum())} dots)", fontsize=7)
        fz.tight_layout()
        fz.savefig(OUT / f"{name}.png")
        plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
