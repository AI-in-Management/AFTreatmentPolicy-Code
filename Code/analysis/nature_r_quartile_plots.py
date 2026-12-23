"""Plot ascending quartiles of predicted benefit with AIPW confidence limits."""
import numpy as np


NATURE_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": .6, "axes.edgecolor": "black", "axes.labelcolor": "black",
    "xtick.color": "black", "ytick.color": "black", "text.color": "black",
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}
_EFFECT_COLOR = "black"


def _draw(ax, frame, title, outcome_model="R"):
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(.6)
        ax.spines[side].set_color("black")
    ax.grid(False)
    ax.tick_params(direction="out", width=.6, length=2.5, pad=2, colors="black", labelsize=6)
    ax.set_title(title, fontsize=7, color="black", pad=16)
    ax.text(.5, 1.025, f"{outcome_model}-outcome AIPW (95% CI)", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6, color="black")
    ax.set_ylabel("AIPW effect (percentage points)", fontsize=7, color="black")
    available = bool(frame.ranking_available.all())
    if available:
        ax.axhline(0, color="#777777", linewidth=.5, linestyle=(0, (2, 2)), zorder=0)
        x = frame.group_rank.to_numpy()
        mean = 100 * frame.effect.to_numpy()
        has_ci = frame.ci_available.to_numpy(dtype=bool)
        if has_ci.any():
            errors = 100 * np.vstack((frame.effect-frame.ci_lo, frame.ci_hi-frame.effect))
            ax.errorbar(x[has_ci], mean[has_ci], yerr=errors[:, has_ci], fmt="o",
                        color=_EFFECT_COLOR, markeredgewidth=.6, markersize=3.4,
                        elinewidth=.75, capthick=.75, capsize=2, zorder=3,
                        label=f"{outcome_model}-outcome AIPW")
        if (~has_ci).any():
            ax.plot(x[~has_ci], mean[~has_ci], linestyle="None", marker="o", color=_EFFECT_COLOR,
                    markerfacecolor="white", markeredgewidth=.75, markersize=3.4, zorder=3)
        ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
        ax.set_xlim(.5, 4.5)
        ax.set_xlabel("Predicted-benefit quartile\nQ1 lowest; Q4 highest", fontsize=6, labelpad=4)
        ax.margins(y=.12)
    else:
        ax.text(.5, .5, "No predicted heterogeneity\nBenefit ranking unavailable",
                transform=ax.transAxes, ha="center", va="center", fontsize=7, color="black")
        ax.set_xticks([])
        ax.tick_params(axis="y", left=False, labelleft=False)
    flags = []
    if frame.flag_boundary_tie.any():
        flags.append("Ties at quartile boundaries")
    if frame.flag_low_support.any():
        flags.append("Sparse treatment arm")
    if available and not frame.ci_available.all():
        flags.append("Hollow marker: CI unavailable")
    if flags:
        ax.text(.5, -.34, "\n".join(flags), transform=ax.transAxes,
                ha="center", va="top", fontsize=5, color="#444444")
