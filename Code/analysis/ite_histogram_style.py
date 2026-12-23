"""Count and render predicted effects with shared histogram bins for the paper."""
from __future__ import annotations

import numpy as np

from nature_r_quartile_plots import NATURE_RC


_SERIES = {
    "negative": ((1.0, 0.6, 0.6, 0.5), "Predicted benefit < 0"),
    "positive": ((0.6, 0.8, 1.0, 0.5), "Predicted benefit > 0"),
    "zero": ((0.5, 0.5, 0.5, 0.5), "Predicted benefit = 0"),
    "observed": ((1.0, 0.6, 0.6, 0.5), "Observed analysis"),
    "refutation": ((0.6, 0.8, 1.0, 0.5), "Refutation"),
}


def _histogram_panels(predictions, edges):
    panels = []
    for cohort, values in predictions.items():
        values_pp = 100 * values
        series = []
        for name, selected in (("negative", values_pp < 0), ("positive", values_pp > 0),
                               ("zero", values_pp == 0)):
            if name == "zero" and not selected.any():
                continue
            counts = np.histogram(values_pp[selected], bins=edges)[0]
            if counts.sum() != selected.sum():
                raise ValueError(f"Histogram bins exclude predictions in {cohort}.")
            series.append({"key": name, "counts": counts})
        panels.append({"title": cohort, "edges": edges, "series": series})
    return panels


def _validated_panel(panel, kind):
    edges = np.asarray(panel["edges"], dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
        raise ValueError("Histogram edges must be finite and strictly increasing.")
    expected = {"negative", "positive", "zero"} if kind == "sign_split" else {"observed", "refutation"}
    series, seen = [], set()
    for record in panel["series"]:
        key = record["key"]
        if key not in expected or key in seen:
            raise ValueError("Histogram series must have unique keys appropriate for their comparison.")
        seen.add(key)
        counts = np.asarray(record["counts"], dtype=float)
        if (counts.ndim != 1 or len(counts) != len(edges) - 1 or not np.isfinite(counts).all()
                or np.any(counts < 0) or not np.array_equal(counts, np.rint(counts))):
            raise ValueError("Histogram counts must be non-negative integers aligned with the bins.")
        series.append((key, counts))
    required = {"negative", "positive"} if kind == "sign_split" else {"observed", "refutation"}
    if not required.issubset(seen):
        raise ValueError("Required histogram comparison series are missing.")
    cohort_n = sum(float(counts.sum()) for _, counts in series)
    if cohort_n <= 0 or (kind == "refutation" and any(counts.sum() <= 0 for _, counts in series)):
        raise ValueError("Histogram density requires nonempty source distributions.")
    order = ["negative", "positive", "zero"] if kind == "sign_split" else ["observed", "refutation"]
    series.sort(key=lambda item: order.index(item[0]))
    return edges, series, cohort_n


def plot_ite_histograms(panels, kind="sign_split", title=None):
    """Plot one or two frozen histograms with the same display style as S9.

    Each panel contains ``title``, ``edges``, and ``series`` records with ``key``
    and ``counts``.  Sign keys are ``negative``, ``positive``, and optionally
    ``zero``; refutation keys are ``observed`` and ``refutation``.  All bars
    begin at zero and remain separate translucent layers.  Returns a Figure.
    """
    import matplotlib.pyplot as plt

    if kind not in ("sign_split", "refutation"):
        raise ValueError("Histogram kind must be sign_split or refutation.")
    panels = list(panels)
    if len(panels) not in (1, 2):
        raise ValueError("One or two histogram panels are required.")
    prepared = [_validated_panel(panel, kind) for panel in panels]
    if len(panels) == 2 and not np.array_equal(prepared[0][0], prepared[1][0]):
        raise ValueError("Paired histogram panels must retain their shared source bins.")

    with plt.rc_context(NATURE_RC):
        fig, axes = plt.subplots(1, len(panels), figsize=((180 if len(panels) == 2 else 88)/25.4, 75/25.4),
                                 sharex=len(panels) == 2, sharey=len(panels) == 2, squeeze=False)
        maximum_density = 0.0
        for index, (ax, panel, (edges, series, cohort_n)) in enumerate(zip(axes[0], panels, prepared)):
            widths = np.diff(edges)
            for key, counts in series:
                normalizer = cohort_n if kind == "sign_split" else float(counts.sum())
                colour, label = _SERIES[key]
                density = counts / (normalizer * widths)
                maximum_density = max(maximum_density, float(density.max()))
                ax.bar(edges[:-1], density, width=widths,
                       align="edge", bottom=0, color=colour, edgecolor="black",
                       linewidth=.5, label=label)
            ax.axvline(0, color=".5", linestyle=(0, (2, 2)), linewidth=.5)
            ax.set_title(str(title if title is not None and len(panels) == 1 else panel.get("title", "")))
            ax.set_xlabel("Predicted ITE (percentage points)")
            ax.legend(loc="upper right", fontsize=5.5, frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
            if len(panels) == 2:
                ax.text(-.08, 1.08, "ab"[index], transform=ax.transAxes, fontweight="bold")
        axes[0, 0].set_ylabel("Density")
        # Reserve space above the highest bar for the complete comparison legend.
        headroom = 1.30 if max(len(series) for _, series, _ in prepared) <= 2 else 1.45
        for ax in axes[0]:
            ax.set_ylim(0, headroom * maximum_density)
        if len(panels) == 2:
            fig.subplots_adjust(left=.09, right=.98, bottom=.22, top=.83, wspace=.18)
        else:
            fig.subplots_adjust(left=.18, right=.98, bottom=.22, top=.83)
    return fig
