import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def plot_constraint_histograms(
        iso: np.ndarray,
        observed: float,
        constraints: pd.DataFrame,
        scores: dict[tuple[str, str], np.ndarray],
        title: str = "",
        figsize: tuple[float, float] = (7, 3.8),
        ) -> Figure:
    """Plot 1-D isotropic and constraint scores against a scalar observed score.

    constraints columns: estimate, turbulence_seed, status, n_source,
    f_source, confidence, quantile.
    scores maps (estimate, turbulence_seed) to a 1-D score array.
    """

    seeds = sorted(constraints.turbulence_seed.unique())
    colors = {seed: plt.cm.tab10(i % 10) for i, seed in enumerate(seeds)}

    bins = np.histogram_bin_edges(np.concatenate([iso, [observed], *scores.values()]), bins=40)
    hist = dict(bins=bins, density=True, histtype="step", linewidth=1.4)

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True,
                             layout="constrained")
    
    for ax, (bound, rows) in zip(axes, constraints.groupby("estimate")):
        
        if bound == "Lower":
            ax.hist(iso, color="0.45", label="Isotropic", **hist)
        
        ax.axvline(observed, color="black", label="Observed")
        
        for row in rows.loc[rows.status.isin(["ok", "zero_bound", "not_significant"])].itertuples():
            sample = scores[bound, row.turbulence_seed]
            ax.hist(sample, color=colors[row.turbulence_seed],
                    label=f"{row.turbulence_seed}: {row.f_source:.2%}", **hist)
            ax.axvline(np.quantile(sample, row.quantile), color=colors[row.turbulence_seed],
                       ls="--", linewidth=1)
        
        notes = "\n".join(f"{status}: {count}" for status, count in rows.status.value_counts().items())
        
        if rows.n_source.eq(0).sum() > 1:
            notes += "\nZero estimates coincide with isotropy"
        
        ax.text(0.97, 0.95, notes, ha="right", va="top", transform=ax.transAxes, fontsize=7)
        ax.set_title(f"{bound}: C = {rows.confidence.iloc[0]:g}\n"
                     rf"$q={rows['quantile'].iloc[0]:.5g}$", loc="left", fontsize=10)
        
        ax.set(xlabel=r"Source score $\xi_i$", xlim=(bins[0], bins[-1]))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
                  fontsize=6.5, handlelength=1.6, columnspacing=0.8)
        
    axes[0].set_ylabel("Probability density")

    fig.suptitle(title, fontsize=11)

    return fig


def plot_seed_constraints(
        constraints: pd.DataFrame,
        title: str = "",
        figsize: tuple[float, float] = (9.5, 4),
        ) -> Figure:
    """Plot lower/upper bounds on shared confidence rows, with combined counts.

    constraints columns: estimate, turbulence_seed, status, f_source,
    seed_role, confidence, bracket_low.
    Hollow circles at 0% indicate insignificant lower estimates.
    """
    seeds = sorted(constraints.turbulence_seed.unique())
    colors = {seed: plt.cm.tab10(i % 10) for i, seed in enumerate(seeds)}
    markers = {"Lower": "o", "Upper": "s"}

    valid = constraints.status.isin(["ok", "zero_bound", "not_significant"])
    groups = list(constraints.groupby("confidence"))

    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    counts = []
    for position, (confidence, rows) in enumerate(groups):
        for bound, bounds in rows.groupby("estimate"):

            resolved = bounds.loc[valid]
            offsets = np.linspace(-0.12, 0.12, len(resolved)) if len(resolved) > 1 else [0]

            for offset, row in zip(offsets, resolved.itertuples()):

                insignificant = bound == "Lower" and row.status == "not_significant"
                color = colors[row.turbulence_seed]

                ax.scatter(0 if insignificant else 100 * row.f_source, position + offset,
                           marker=markers[bound], s=25,
                           facecolor="none" if insignificant else color,
                           edgecolor=color if insignificant else "white",
                           linewidth=1 if insignificant else 0.5)
                
            values = 100 * resolved.f_source.to_numpy()

            if len(values) > 1 and not resolved.status.eq("not_significant").all():
                median = np.median(values)
                ax.errorbar(median, position + 0.16,
                            xerr=[[median - values.min()], [values.max() - median]],
                            fmt="D", color="black", markersize=2, capsize=3, linewidth=1.1)
                
        failures = rows.loc[~valid, "status"].value_counts()
        note = f"{valid.loc[rows.index].sum()}/{len(rows)}"
        note += "".join(f"\n{status}: {count}" for status, count in failures.items())
        counts.append(note)

    maximum = max(1, 100 * constraints[["f_source", "bracket_low"]].max().max())

    ax.set(yticks=range(len(groups)), yticklabels=[f"{c:g}" for c, rows in groups],
           xlim=(-0.025 * maximum, 1.2 * maximum), 
           ylim=(-0.45, len(groups) - 0.45),
           xlabel=r"Source-event fraction $f$ (%)", 
           ylabel=r"Confidence")
    
    ax.tick_params(axis="y", which="minor", left=False, right=False)

    right = ax.twinx()
    right.set(ylim=ax.get_ylim(), yticks=range(len(groups)), yticklabels=counts,
              ylabel="Constraints shown / total")
    right.tick_params(axis="y", which="minor", left=False, right=False)

    ax.set_title(title, loc="left", pad=28)
    ax.text(0, 1.04, "Black diamonds: median; whiskers: observed min–max range",
            transform=ax.transAxes, fontsize=10)

    handles = [Line2D([], [], marker="o", color=colors[row.turbulence_seed],
                      linestyle="none", markersize=3, label=f"{row.turbulence_seed} ({row.seed_role})")
               for row in constraints.loc[valid].drop_duplicates("turbulence_seed").itertuples()]
    handles += [Line2D([], [], marker=marker, color="black", linestyle="none", markersize=4,
                       label=bound) for bound, marker in markers.items()]
    
    if ((constraints.estimate == "Lower") & (constraints.status == "not_significant")).any():
        handles.append(Line2D([], [], marker="o", markerfacecolor="none", color="black",
                              linestyle="none", markersize=5,
                              label="Compatible with zero"))
        
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9)
    return fig
