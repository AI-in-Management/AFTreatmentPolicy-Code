"""Historical binary cohort flow in the manuscript's Figure 1 layout."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Polygon, Rectangle
from matplotlib.textpath import TextToPath
import numpy as np
import pandas as pd

from legacy_cohort_counts import verified_flow


ROOT = Path(__file__).resolve().parents[2]
LABELS = (
    ("all", "All stays"),
    ("af", "Stays with AF"),
    ("noaf", "Stays without AF at ICU admission"),
    ("prev_arr", "Stays without previous significant arrhythmia/pacemaker"),
    ("hemo_instability", "Stays with hemodynamic instability/worsening"),
    ("af_at_hemo_instability", "Stays with AF at hemodynamic instability onset"),
    ("amio_before_inbetween", "Stays without treatment within 12 hours of hemodynamic\nworsening and without treatment between the end of the\ntreatment window and outcome evaluation"),
    ("cv_inbetween", "Stays without electrical cardioversion between time zero\nand outcome evaluation"),
    ("complete", "Stays with measured outcomes and known treatment"),
)
# Coordinates in PDF points measured from the original page's crop box.
# The final cohort occupies the former HR box. All other locations are preserved.
TOPS = (2.917, 67.368, 131.440, 195.467, 259.406, 323.429, 387.451, 470.901, 549.660)
HEIGHTS = (44.798, 44.648, 44.515, 44.516, 44.515, 44.515, 64.218, 58.916, 44.515)


def load_counts(seed_path):
    result = []
    with np.load(seed_path, allow_pickle=False) as model:
        for site, model_key in (("miiv", "mimic_ids"), ("aumc", "ext_ids")):
            path = ROOT / f"data/final/amio/df_{site}_main_with_ids.parquet"
            site_record = verified_flow(site, path)
            frame = pd.read_parquet(path)
            included = frame.dropna(subset=["treated", "hemo_control", "rhythm_control", "rate_control"])
            np.testing.assert_array_equal(np.sort(included.stay_id), np.sort(model[model_key]))
            counts = site_record["stages"]
            if counts["cv_inbetween"] != len(frame) or counts["complete"] != len(included):
                raise ValueError(f"Figure 1 and fitted population differ for {site}")
            ordered = [counts[k] for k, _ in LABELS]
            if any(a < b for a, b in zip(ordered, ordered[1:])):
                raise ValueError(f"Non-monotone flow for {site}")
            result.append(ordered)
    return list(zip(*result))


def render(rows, path):
    width, height = 409.3105, 598.55
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    family = FontProperties(fname=findfont(FontProperties(family=["Arial", "Liberation Sans", "DejaVu Sans"]))).get_name()
    font = FontProperties(family=family, size=9.96)
    small = FontProperties(family=family, size=6.72)
    italic = FontProperties(family=family, size=9.96, style="italic")
    metrics = TextToPath()
    left, len_left = 3.1105, 278.166
    right, len_right = 317.5035, 87.874
    middle = left + len_left / 2

    def text_line(center, baseline, chunks):
        spans = [metrics.get_text_width_height_descent(s, prop, ismath=False)[0] for s, prop, _ in chunks]
        x = center - sum(spans) / 2
        for (s, prop, shift), advance in zip(chunks, spans):
            ax.text(x, baseline + shift, s, ha="left", va="baseline", fontproperties=prop)
            x += advance

    def two_counts(center, baseline, pair, total=False):
        for i, (label, count) in enumerate(zip(("MIMIC-IV", "AUMCdb"), pair)):
            chunks = ([("N", italic, 0), (f"={count:,} ({label})", font, 0)] if total else
                      [("n", italic, 0), (label, small, 2.4), (f" = {count:,}", font, 0)])
            text_line(center, baseline + 12 * i, chunks)

    for idx, ((key, label), top, h, pair) in enumerate(zip(LABELS, TOPS, HEIGHTS, rows)):
        fill = (.749, .749, .749, .8) if idx == 0 else ((0, .69, .314, .502) if key == "complete" else "white")
        ax.add_patch(Rectangle((left, top), len_left, h, edgecolor="black", facecolor=fill, linewidth=1))
        lines = label.splitlines()
        baseline = top + h / 2 - (len(lines) + 1) * 6 + 3.4
        for j, line in enumerate(lines):
            ax.text(middle, baseline + j * 12, line, ha="center", va="baseline", fontproperties=font)
        two_counts(middle, baseline + len(lines) * 12, pair, total=idx == 0)
        if not idx:
            continue
        previous_bottom = TOPS[idx - 1] + HEIGHTS[idx - 1]
        branch_y = (previous_bottom + top) / 2
        ax.plot((middle, middle), (previous_bottom, top - 4), color="black", lw=.5)
        ax.add_patch(Polygon([(middle - 3.0, top - 5.5), (middle + 3.0, top - 5.5), (middle, top)],
                             closed=True, facecolor="black", edgecolor="none"))
        ax.plot((middle, right - 4), (branch_y, branch_y), color="black", lw=.5)
        ax.add_patch(Polygon([(right - 5.5, branch_y - 3), (right - 5.5, branch_y + 3), (right, branch_y)],
                             closed=True, facecolor="black", edgecolor="none"))
        ax.add_patch(Rectangle((right, branch_y - 22.324), len_right, 44.648,
                               edgecolor="black", facecolor=(1, 0, 0, .4), linewidth=1))
        excluded = tuple(prev - now for prev, now in zip(rows[idx - 1], pair))
        ax.text(right + len_right / 2, branch_y - 8.6, "Excluded", ha="center", va="baseline", fontproperties=font)
        two_counts(right + len_right / 2, branch_y + 3.4, excluded)
    fig.savefig(path, format="pdf", metadata={"Title": "Cohort selection for the main binary analysis"})
    plt.close(fig)
