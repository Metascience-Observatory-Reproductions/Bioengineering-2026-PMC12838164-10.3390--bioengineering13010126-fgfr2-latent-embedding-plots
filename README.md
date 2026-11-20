# Reproducing data in "DyVarMap: Integrating Conformational Dynamics and Interpretable Machine Learning for Cancer-Associated Missense Variant Classification in FGFR2" with a random number generator

**Summary**

- All 26,880 dots of the three vector scatter plots "SPIB Latent Embedding" (Figure 5, page 12), the four density-landscape panels of Figure 6 (page 13) and the cluster plot of Figure 7 (page 14) have both coordinates (σ1, σ2) equal to the output of NumPy's seeded normal generator: 53,760 of 53,760 plotted values, within 5e-5 axis units (about 0.002 pt).
- Recipe: `np.random.RandomState(42).normal(mean, sd, n)` for Figure 5 (WT, Benign, two Pathogenic clouds, in plot order) and `RandomState(2024)` for Figure 6. Every mean and sd is a round number (for example WT: mean 0, sd 0.06). Figure 7 plots the same 7,680 points as Figure 5.
- The paper presents the points as "Two-dimensional embeddings (σ1, σ2) learned from the combined ensemble of 15,360 minimized structures". It does not say that they were drawn from a generator.
- Supporting observations: Figures 5 and 6, which the paper presents as the SPIB embedding of the same ensemble, use different seeds and different constants; Figure 6 panel A (captioned "all 15,360 structures") shows 3,840 dots, drawn with the pathogenic constants only.

## Paper

Yiyang Lian and Amarda Shehu, "DyVarMap: Integrating Conformational Dynamics and Interpretable Machine Learning for Cancer-Associated Missense Variant Classification in FGFR2", *Bioengineering* 2026, 13(1), 126. DOI: [10.3390/bioengineering13010126](https://doi.org/10.3390/bioengineering13010126); Europe PMC: [PMC12838164](https://europepmc.org/article/PMC/PMC12838164).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The values are the plotted dots of three matplotlib scatter plots in the article PDF; the paper has no data file ("Data Availability Statement: Data is contained within the article.") and no code ("scripts used for feature extraction, manifold learning, and supervised modeling will be released upon publication", Section 3.2.1). `extract_figure_points.py` reads each dot's centre and the axis tick marks from the PDF and writes `Bioengineering-2026-PMC12838164-10.3390--bioengineering13010126-fgfr2-latent-embedding-plots.csv` (σ1, σ2 per dot, in the order the PDF draws them).

What the paper says about them:

- Figure 5: "SPIB latent space of FGFR2 variants. Two-dimensional embeddings (σ1, σ2) learned from the combined ensemble of 15,360 minimized structures (6 variants × 2 rMSA depths × 1280 conformers). WT and benign variants cluster tightly, while pathogenic variants show greater spread, indicating enhanced conformational diversity."
- Figure 6 caption: "(A) Overview of all 15,360 structures from the combined ensemble projected onto the SPIB latent embedding, with color denoting mutational class." Section 4.4.2: "Panel A shows the overall distribution of all 7680 structures in SPIB space".
- Figure 7: "Metastable clusters identified in SPIB latent space. HDBSCAN reveals three dominant basins among minimized FGFR2 structures."
- Section 4.4.1: "SPIB is trained on the combined ensemble of 15,360 energy-minimized structures from WT, benign, and pathogenic variants". The only randomness the Methods describe (Section 3.2.1) is structure generation: "five independent random seeds were used, each producing 256 structures".

## Finding

Complete generating program (Python, NumPy only), as the authors would probably have written it; their code is not available:

```python
import numpy as np


def clouds(rng, spec):
    """For each cloud: sigma1 = normal(mean1, sd1, n), then sigma2 = normal(mean2, sd2, n)."""
    out = []
    for mean1, sd1, mean2, sd2, n in spec:
        s1 = rng.normal(mean1, sd1, n)
        s2 = rng.normal(mean2, sd2, n)
        out.append(np.column_stack([s1, s2]))
    return np.vstack(out)


# (mean1, sd1, mean2, sd2, n)
WT5 = (0.00, 0.06, 0.00, 0.06, 1280)
BENIGN5 = (0.16, 0.09, 0.11, 0.09, 2560)
PATHOGENIC5 = [(0.52, 0.10, -0.18, 0.10, 1920), (0.70, 0.20, 0.44, 0.15, 1920)]
PATHOGENIC6 = [(1.00, 0.32, 0.80, 0.22, 2112), (1.50, 0.17, 0.12, 0.13, 1728)]
BENIGN6 = (0.35, 0.19, 0.18, 0.16, 2560)
WT6 = (0.00, 0.14, 0.00, 0.14, 1280)

# Figure 5: seed 42, clouds in the order WT, Benign, Pathogenic (two clouds); draws 0-15359
rng = np.random.RandomState(42)
fig5 = clouds(rng, [WT5, BENIGN5] + PATHOGENIC5)           # 7680 points

# Figure 7 plots the same 7680 points, coloured by HDBSCAN cluster
fig7 = fig5

# Figure 6: seed 2024; panels A, D and C continue one stream, panel B starts it again
rng = np.random.RandomState(2024)
fig6_A = clouds(rng, PATHOGENIC6)                          # draws 0-7679, 3840 points
fig6_D = clouds(rng, PATHOGENIC6)                          # draws 7680-15359, 3840 points
fig6_C = clouds(rng, [BENIGN6])                            # draws 15360-20479, 2560 points
rng = np.random.RandomState(2024)
fig6_B = clouds(rng, [WT6])                                # draws 0-2559, 1280 points

for name, a in [("fig5", fig5), ("fig6_A", fig6_A), ("fig6_B", fig6_B), ("fig6_C", fig6_C), ("fig6_D", fig6_D)]:
    print(name, a.shape, a[0])
```

- **Distributions.** Every cloud is a bivariate normal with independent σ1 and σ2: `rng.normal(mean, sd, n)` for σ1, then the same for σ2. Figure 5: WT (0, 0.06; 0, 0.06; n = 1280), Benign (0.16, 0.09; 0.11, 0.09; 2560), Pathogenic (0.52, 0.10; -0.18, 0.10; 1920) and (0.70, 0.20; 0.44, 0.15; 1920). Figure 6: pathogenic (1.00, 0.32; 0.80, 0.22; 2112) and (1.50, 0.17; 0.12, 0.13; 1728), benign (0.35, 0.19; 0.18, 0.16; 2560), WT (0, 0.14; 0, 0.14; 1280).
- **Stream positions.** Figure 5: one seed-42 stream, draws 0-15359, cloud after cloud. Figure 6: seed 2024; panel A draws 0-7679, panel D 7680-15359, panel C 15360-20479; panel B (WT) restarts the seed (draws 0-2559).
- **Figure 7.** Its 7,680 dots are the Figure 5 points, drawn in cluster colours; each dot is matched to the generated point nearest to it, and the match is one-to-one. The cluster colours follow the generated clouds (observation 5).
- **Derived columns:** none; the paper's density landscapes are not tested (Open checks).
- The paper does not say that any of these values were simulated.

Replay: `python replay.py` reads the points CSV, regenerates every dot, writes `compare.csv` and prints

```
53760 of 53760 plotted sigma values reproduced within 5e-05 axis units
```

A dot position in a PDF has no printed digits, so the tolerance is in axis units: the largest difference is 3.7e-05 (Figure 6 panel D), the largest residual of a free fit is 0.0008 pt, and the dots are 0.96-1.72 pt wide. The screen's own replay kit counts "19 of 51229" because it uses the float32 resolution of the page coordinate (about 1e-8) as its tolerance; that number, and the "values reproduced" column of the Generator details section below (in PDF points), are artefacts of the tolerance, not a measure of the match.

## Published vs generated values

σ values read from the PDF (published) and generated by the program above, first, second and last dot of each cloud (`compare.csv` has all 26,880 dots):

<table>
<tr><th rowspan="2">Figure, panel</th><th rowspan="2">cloud</th><th rowspan="2">draw</th><th colspan="2">σ<sub>1</sub></th><th colspan="2">σ<sub>2</sub></th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>5</td><td>WT</td><td>0</td><td>0.02980</td><td>0.02980</td><td>0.00801</td><td>0.00801</td></tr>
<tr><td>5</td><td>WT</td><td>1</td><td>-0.00830</td><td>-0.00830</td><td>-0.00915</td><td>-0.00915</td></tr>
<tr><td>5</td><td>WT</td><td>1279</td><td>-0.01855</td><td>-0.01855</td><td>0.05546</td><td>0.05546</td></tr>
<tr><td>5</td><td>Benign</td><td>0</td><td>0.06875</td><td>0.06875</td><td>-0.01425</td><td>-0.01425</td></tr>
<tr><td>5</td><td>Benign</td><td>1</td><td>0.16771</td><td>0.16771</td><td>0.07075</td><td>0.07075</td></tr>
<tr><td>5</td><td>Benign</td><td>2559</td><td>0.23351</td><td>0.23352</td><td>0.03118</td><td>0.03118</td></tr>
<tr><td>5</td><td>Pathogenic 1</td><td>0</td><td>0.57328</td><td>0.57328</td><td>-0.39975</td><td>-0.39975</td></tr>
<tr><td>5</td><td>Pathogenic 1</td><td>1</td><td>0.43945</td><td>0.43945</td><td>-0.05313</td><td>-0.05313</td></tr>
<tr><td>5</td><td>Pathogenic 1</td><td>1919</td><td>0.48758</td><td>0.48758</td><td>-0.20837</td><td>-0.20837</td></tr>
<tr><td>5</td><td>Pathogenic 2</td><td>0</td><td>0.96327</td><td>0.96327</td><td>0.63094</td><td>0.63094</td></tr>
<tr><td>5</td><td>Pathogenic 2</td><td>1</td><td>0.11827</td><td>0.11827</td><td>0.43053</td><td>0.43054</td></tr>
<tr><td>5</td><td>Pathogenic 2</td><td>1919</td><td>0.61352</td><td>0.61352</td><td>0.29990</td><td>0.29990</td></tr>
<tr><td>6 A</td><td>Pathogenic 1</td><td>0</td><td>1.53378</td><td>1.53378</td><td>0.62266</td><td>0.62266</td></tr>
<tr><td>6 A</td><td>Pathogenic 1</td><td>1</td><td>1.23595</td><td>1.23595</td><td>0.55929</td><td>0.55929</td></tr>
<tr><td>6 A</td><td>Pathogenic 1</td><td>2111</td><td>1.39320</td><td>1.39320</td><td>1.08108</td><td>1.08108</td></tr>
<tr><td>6 A</td><td>Pathogenic 2</td><td>0</td><td>1.10097</td><td>1.10098</td><td>0.05333</td><td>0.05333</td></tr>
<tr><td>6 A</td><td>Pathogenic 2</td><td>1</td><td>1.19885</td><td>1.19886</td><td>-0.07525</td><td>-0.07525</td></tr>
<tr><td>6 A</td><td>Pathogenic 2</td><td>1727</td><td>1.29718</td><td>1.29720</td><td>0.09311</td><td>0.09311</td></tr>
<tr><td>6 D</td><td>Pathogenic 1</td><td>0</td><td>1.24419</td><td>1.24419</td><td>0.83553</td><td>0.83553</td></tr>
<tr><td>6 D</td><td>Pathogenic 1</td><td>1</td><td>1.08617</td><td>1.08617</td><td>1.03775</td><td>1.03775</td></tr>
<tr><td>6 D</td><td>Pathogenic 1</td><td>2111</td><td>0.61114</td><td>0.61116</td><td>0.99350</td><td>0.99352</td></tr>
<tr><td>6 D</td><td>Pathogenic 2</td><td>0</td><td>1.55041</td><td>1.55043</td><td>-0.00015</td><td>-0.00013</td></tr>
<tr><td>6 D</td><td>Pathogenic 2</td><td>1</td><td>1.56670</td><td>1.56671</td><td>0.04822</td><td>0.04824</td></tr>
<tr><td>6 D</td><td>Pathogenic 2</td><td>1727</td><td>1.41276</td><td>1.41279</td><td>0.03269</td><td>0.03271</td></tr>
<tr><td>6 C</td><td>Benign</td><td>0</td><td>0.25088</td><td>0.25088</td><td>0.34819</td><td>0.34819</td></tr>
<tr><td>6 C</td><td>Benign</td><td>1</td><td>0.38016</td><td>0.38016</td><td>0.04227</td><td>0.04227</td></tr>
<tr><td>6 C</td><td>Benign</td><td>2559</td><td>0.06748</td><td>0.06748</td><td>0.20475</td><td>0.20476</td></tr>
<tr><td>6 B</td><td>WT</td><td>0</td><td>0.23353</td><td>0.23353</td><td>0.03862</td><td>0.03862</td></tr>
<tr><td>6 B</td><td>WT</td><td>1</td><td>0.10323</td><td>0.10323</td><td>0.14953</td><td>0.14953</td></tr>
<tr><td>6 B</td><td>WT</td><td>1279</td><td>-0.06429</td><td>-0.06428</td><td>0.04036</td><td>0.04036</td></tr>
<tr><td>7 (dot 1)</td><td>WT</td><td>0</td><td>0.02980</td><td>0.02980</td><td>0.00801</td><td>0.00801</td></tr>
<tr><td>7 (dot 2)</td><td>WT</td><td>1</td><td>-0.00830</td><td>-0.00830</td><td>-0.00915</td><td>-0.00915</td></tr>
<tr><td>7 (dot 7680)</td><td>Pathogenic 2</td><td>1919</td><td>0.61352</td><td>0.61352</td><td>0.29991</td><td>0.29990</td></tr>
</table>

## Figure overlays

Red ring: published point the generator reproduces; black `+`: the generated value; grey ring: published point not reproduced (none).

![Figure 5: 7680 of 7680 points reproduced](overlays/figure_5_overlay.png)

Figure 5 of Lian et al. 2026 (CC BY 4.0), with markers added.

![Figure 5 close-up](overlays/figure_5_zoom_pathogenic2.png)

![Figure 6: 11520 of 11520 points reproduced](overlays/figure_6_overlay.png)

Figure 6 of Lian et al. 2026 (CC BY 4.0), with markers added.

![Figure 6 close-up](overlays/figure_6_zoom_panel_B.png)

![Figure 7: 7680 of 7680 points reproduced](overlays/figure_7_overlay.png)

Figure 7 of Lian et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations (`python checks.py`)

1. **Round constants.** A free least-squares fit of each of the 20 cloud-axes against the stream gives means and sds that are round to 4-5 decimals (for example 0.52000 + 0.10000 z), with residuals up to 1.3e-05 axis units (0.0008 pt).
2. **Seed control.** Correlation of the Figure 5 WT σ1 with the seed-42 stream is 1.000000; of 64 other seeds tried the best is 0.091. For the Figure 6 WT cloud and seed 2024 the figures are 1.000000 and 0.061.
3. **Different embeddings under one name.** Figures 5 and 6 use different seeds and constants (WT sd 0.06 against 0.14; benign centre (0.16, 0.11) against (0.35, 0.18)), although the paper describes both as the SPIB embedding of the same ensemble.
4. **Figure 7 is Figure 5.** All 7,680 dots match 7,680 different Figure 5 points (largest difference 1.2e-05); within each colour the stream index increases along the drawing order.
5. **Clusters follow the generated clouds.** Of the 3,647 orange dots, 1,233 are WT, 2,394 Benign and 20 Pathogenic; 1,657 of the 1,665 green dots are Pathogenic 1 and 1,656 of the 1,658 blue dots are Pathogenic 2; the 710 grey dots come from all four clouds.
6. **Dot counts.** Figures 5 and 7 plot 7,680 dots, not the 15,360 structures of the caption; Figure 6 panels A, D (pathogenic) have 3,840 dots, B (WT) 1,280, C (benign) 2,560. Panel A is a single colour and has the pathogenic constants only.
7. **Cluster stars.** The three red stars of Figure 7 lie 0.0015-0.0034 from the centroid of the dots of the cluster colour they mark.
8. **Other figures.** Only pages 12-14 contain vector scatter plots; pages 4, 9, 10, 14, 16, 17 and 18 contain embedded raster images, which were not tested.

## Technical notes

- `RandomState.normal(loc, scale, n)` is `loc + scale * z` with `z` from the legacy polar-method normal generator, which produces normals in pairs. All cloud sizes are even, so no cached normal carries over between calls and the recipe is the screen's `numpy_legacy:normal:even`.
- σ1 of a cloud takes n consecutive draws, σ2 the next n; the next cloud follows.
- PDF y coordinates grow downwards; the axis calibration is fitted to the tick marks (tick residual below 4e-07) and the minus signs of tick labels, which are drawn as rectangles, are inferred from their position before the zero tick.

## Not explained

- Why Figure 6 restarts seed 2024 for panel B, and why panel D repeats the pathogenic constants of panel A with later draws.
- Why 7,680 dots are plotted where the captions say 15,360 structures, and why Figure 6 panel A shows only the pathogenic constants.
- The density landscapes (colour maps) and HDBSCAN labels were not reproduced or tested.
- Whether the plotted points are the output of a trained SPIB model that happens to equal generator output, or came from the generator in some other way; the match does not say.

## Open checks

- The authors' earlier version, "DyVarMap: An Interpretable, Dynamics-Aware Framework for Missense Variant Classification" (Companion Proceedings of ACM-BCB 2025, DOI 10.1145/3768322.3769028, title taken from its Crossref record), was not retrieved because no open licence was found; its embedding figure could be compared.
- The raster figures (pages 4, 9, 10, 14, 16-18, including Figure 12, the SPIB embedding of A628T) were not tested.
- Whether the Figure 6 density landscapes are kernel-density estimates of these same points.
- The code and data the paper says "will be released upon publication" were not found.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], x 'p12-fam0' | `np.random.seed(42)`, then `np.random.normal(284.8069543557753, 16.174485215035876, 5120)` | — | 2560–5119 | 2 of 2560 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], y 'p12-fam0' | `np.random.seed(42)`, then `334.0985645388491 + -16.85699713128266 * np.random.standard_normal(7680)` | — | 5120–7679 | 0 of 2559 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], x 'p12-fam0' | `np.random.seed(42)`, then `np.random.normal(349.5050450626721, 17.971628115068107, 9600)` | — | 7680–9599 | 0 of 1919 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], x 'p12-fam0' | `np.random.seed(42)`, then `np.random.normal(381.8542921823386, 35.94324985707967, 13440)` | — | 11520–13439 | 1 of 1918 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], y 'p12-fam0' | `np.random.seed(42)`, then `388.41559429171855 + -18.729985755415555 * np.random.standard_normal(11520)` | — | 9600–11519 | 0 of 1919 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], y 'p12-fam0' | `np.random.seed(42)`, then `272.289692467089 + -28.095001971426715 * np.random.standard_normal(15360)` | — | 13440–15359 | 2 of 1919 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], x 'p12-fam0' | `np.random.seed(42)`, then `np.random.normal(256.0529021231572, 10.782987673145714, 1280)` | — | 0–1279 | 0 of 1279 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 12], y 'p12-fam0' | `np.random.seed(42)`, then `354.70154302850847 + -11.237996349519419 * np.random.standard_normal(2560)` | — | 1280–2559 | 0 of 1280 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], x 'p13-fam0' | `np.random.seed(2024)`, then `np.random.normal(242.5157606389262, 11.237738548123067, 2112)` | — | 0–2111 | 0 of 2111 |
| F2B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], y 'p13-fam0' | `np.random.seed(2024)`, then `128.02225130942512 + -13.300091574234672 * np.random.standard_normal(4224)` | — | 2112–4223 | 0 of 2111 |
| F2B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], x 'p13-fam6' | `np.random.seed(2024)`, then `np.random.normal(415.3184436476162, 12.186883243416405, 9792)` | — | 7680–9791 | 1 of 2110 |
| F2B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], y 'p13-fam6' | `np.random.seed(2024)`, then `286.43019497836167 + -12.878036762698738 * np.random.standard_normal(11904)` | — | 9792–11903 | 1 of 2111 |
| F2B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], x 'p13-fam0' | `np.random.seed(2024)`, then `np.random.normal(260.0744430094762, 5.970041763221146, 5952)` | — | 4224–5951 | 2 of 1727 |
| F2B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], y 'p13-fam0' | `np.random.seed(2024)`, then `169.13160954047243 + -7.859132641499417 * np.random.standard_normal(7680)` | — | 5952–7679 | 1 of 1727 |
| F2B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], x 'p13-fam6' | `np.random.seed(2024)`, then `np.random.normal(434.359746036659, 6.474277852099475, 13632)` | — | 11904–13631 | 0 of 1727 |
| F2B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], y 'p13-fam6' | `np.random.seed(2024)`, then `326.23562065743295 + -7.609746411412775 * np.random.standard_normal(15360)` | — | 13632–15359 | 1 of 1727 |
| F2B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], x 'p13-fam2' | `np.random.seed(2024)`, then `np.random.normal(390.73734299150067, 5.453698368320562, 1280)` | — | 0–1279 | 0 of 1278 |
| F2B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], y 'p13-fam2' | `np.random.seed(2024)`, then `165.6188243136712 + -8.827275552990857 * np.random.standard_normal(2560)` | — | 1280–2559 | 1 of 1279 |
| F2B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 13], x 'p13-fam4' | `np.random.seed(2024)`, then `np.random.normal(226.8990744545957, 7.991652884532331, 16000)` | — | 15360–15999 | 0 of 639 |
| F3B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(245.33595141378683, 10.782914124547023, 5120)` | — | 2560–5119 | 0 of 2560 |
| F3B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `300.82294490236933 + -11.237942659128622 * np.random.standard_normal(7680)` | — | 5120–7679 | 1 of 2559 |
| F3B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(288.4676315698329, 11.981037239491894, 9600)` | — | 7680–9599 | 0 of 1919 |
| F3B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(310.03363811706623, 23.96203123343064, 13440)` | — | 11520–13439 | 1 of 1918 |
| F3B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `337.03351226285605 + -12.48660051427262 * np.random.standard_normal(11520)` | — | 9600–11519 | 0 of 1920 |
| F3B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `259.6164133224942 + -18.72987942957323 * np.random.standard_normal(15360)` | — | 13440–15359 | 2 of 1919 |
| F3B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16624525980802, 7.188607669128439, 1280)` | — | 0–1279 | 1 of 1279 |
| F3B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.5584185603373 + -7.491953486300081 * np.random.standard_normal(2560)` | — | 1280–2559 | 1 of 1279 |
| F3B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16620200283626, 7.188610841573825, 236)` | — | 76–235 | 0 of 159 |
| F3B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.5585454536866 + -7.491954844317626 * np.random.standard_normal(1516)` | — | 1356–1515 | 0 of 160 |
| F3B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.1662938276345, 7.188610273506058, 470)` | — | 383–469 | 0 of 87 |
| F3B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.5584338765649 + -7.491951010935236 * np.random.standard_normal(1750)` | — | 1663–1749 | 0 of 86 |
| F3B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(245.33601698462, 10.782919013267357, 3867)` | — | 3797–3866 | 0 of 68 |
| F3B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `300.8229557389643 + -11.237931561978748 * np.random.standard_normal(6427)` | — | 6357–6426 | 0 of 69 |
| F3B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(245.33596316611636, 10.782913194340205, 2801)` | — | 2735–2800 | 0 of 66 |
| F3B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `300.82319520435044 + -11.237930353884462 * np.random.standard_normal(5361)` | — | 5295–5360 | 0 of 64 |
| F3B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16625686204736, 7.188610754072872, 904)` | — | 839–903 | 0 of 64 |
| F3B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(245.33588603932665, 10.782914549268899, 4850)` | — | 4785–4849 | 0 of 64 |
| F3B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.5583458072679 + -7.491954996141188 * np.random.standard_normal(2184)` | — | 2119–2183 | 0 of 64 |
| F3B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `300.8228002144639 + -11.237918684196078 * np.random.standard_normal(7410)` | — | 7345–7409 | 0 of 65 |
| F3B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16616485803004, 7.18860933848309, 66)` | — | 10–65 | 0 of 54 |
| F3B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.5585905703127 + -7.491956222958082 * np.random.standard_normal(1346)` | — | 1290–1345 | 1 of 55 |
| F3B23 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16630189894127, 7.188610950727271, 369)` | — | 315–368 | 0 of 52 |
| F3B24 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.558404056931 + -7.491949466813377 * np.random.standard_normal(1649)` | — | 1595–1648 | 0 of 53 |
| F3B25 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(245.33597678215435, 10.78291616508721, 3925)` | — | 3872–3924 | 0 of 51 |
| F3B26 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `300.8229653673756 + -11.237927336524137 * np.random.standard_normal(6485)` | — | 6432–6484 | 0 of 52 |
| F3B27 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16632184416315, 7.188611778289155, 744)` | — | 692–743 | 0 of 51 |
| F3B28 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16624605309482, 7.188610715415603, 1031)` | — | 979–1030 | 0 of 50 |
| F3B29 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.5583378556381 + -7.491951550791665 * np.random.standard_normal(2024)` | — | 1972–2023 | 0 of 51 |
| F3B30 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.55831196864887 + -7.491956815667864 * np.random.standard_normal(2311)` | — | 2259–2310 | 0 of 51 |
| F3B31 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.1662288214357, 7.188608359273577, 1151)` | — | 1102–1150 | 0 of 47 |
| F3B32 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.55831509056446 + -7.491958166240281 * np.random.standard_normal(2431)` | — | 2382–2430 | 0 of 47 |
| F3B33 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.166287917295, 7.188610545067411, 630)` | — | 584–629 | 0 of 45 |
| F3B34 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(226.16631292227692, 7.18861234578351, 1237)` | — | 1192–1236 | 0 of 45 |
| F3B35 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(245.33602544659297, 10.782917366766545, 2884)` | — | 2839–2883 | 0 of 44 |
| F3B36 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `314.5583795331051 + -7.491968290299952 * np.random.standard_normal(2517)` | — | 2472–2516 | 0 of 43 |
| F3B37 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `300.8232580629823 + -11.237929891216634 * np.random.standard_normal(5444)` | — | 5399–5443 | 0 of 43 |
| F3B38 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(245.3359513683369, 10.782917847342711, 3236)` | — | 3193–3235 | 0 of 42 |
| F3B39 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], x 'p14-fam0' | `np.random.seed(42)`, then `np.random.normal(310.0336907103289, 23.962036392207477, 12505)` | — | 12462–12504 | 0 of 42 |
| F3B40 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12838164.1/PMC12838164.1.pdf [page 14], y 'p14-fam0' | `np.random.seed(42)`, then `300.8229403284491 + -11.237927495001177 * np.random.standard_normal(5796)` | — | 5753–5795 | 0 of 42 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Bioengineering-2026-PMC12838164-10.3390--bioengineering13010126-fgfr2-latent-embedding-plots.csv` | the 26,880 plotted dots: figure, panel, colour, PDF position (pt), σ1 and σ2 read off the axes |
| `axes.csv` | tick marks used to calibrate each panel |
| `extract_figure_points.py` | reads the dots and tick marks from `sources/10.3390--bioengineering13010126.pdf` (not distributed) |
| `replay.py` | regenerates every value with NumPy, writes `compare.csv`, exits non-zero on a mismatch |
| `compare.csv` | published, generated and difference for every dot |
| `checks.py` | the supporting observations above |
| `make_overlays.py`, `overlays/` | the figure overlays |
| `requirements.txt` | `numpy`, `scipy`, `pymupdf`, `matplotlib` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py   # needs the article PDF in sources/
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (funding statement). "This research is based upon work supported by the National Science Foundation under Grant No. 2310113."
