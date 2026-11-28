"""Figures for the paper (v3), as vector PDFs in ../fig/.

    python3 make_figures_v3.py [data_dir]     # default: ./results (see results/MANIFEST.txt)

Inputs (all produced by the run scripts; the ones missing are skipped):
  results_occam.csv           fig_occam.pdf        median spurious-split log BF vs n
  results_full.csv            fig_seeded.pdf       seeded vs stump posterior leaf counts
  results_cell_term.csv       fig_tau_pi.pdf       tau-hat under records closed at a claim
  data_mtpl_r1.npz            fig_exposure.pdf     recorded frequency by exposure
  leafwise_data_r1.csv        fig_leaf_tau.pdf     per-leaf shape: posterior vs frozen
  leafwise_data_fy1.csv         (second panel of fig_leaf_tau, when present)
  results_exposure.csv        fig_regimes.pdf      R2 vs R5 vs R6 by leaf (when present)
  results_*_nbleaf.csv          (the leaf-specific negative binomial, when present)

One fixed colour per leaf model in every figure; frozen leaves dashed.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIG = os.environ.get("FIG_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "paper", "fig")
os.makedirs(FIG, exist_ok=True)

rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
    "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Pagella",
    "mathtext.it": "TeX Gyre Pagella:italic", "mathtext.bf": "TeX Gyre Pagella:bold",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "grid.color": "#e1e0d9", "grid.linewidth": 0.5, "axes.grid": True, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "lines.markersize": 4,
    "legend.frameon": False, "pdf.fonttype": 42,
})
GRID_KW = dict(axis="y")

# one colour per leaf model, fixed order, validated (dataviz palette, light mode)
COLOR = {
    "Poisson": "#2a78d6", "NB1": "#eb6834", "NB1-common": "#1baf7a",
    "PIG1-frozen": "#eda100", "PIG1-conj": "#e87ba4", "PIG1-common": "#008300",
    "PIG2-conj": "#4a3aa7", "NB1-leaf": "#e34948",
}
LABEL = {
    "Poisson": "Poisson", "NB1": "NB, frozen", "NB1-common": "NB, common",
    "PIG1-frozen": "PIG, frozen", "PIG1-conj": "PIG, leaf-specific", "PIG1-common": "PIG, common",
    "PIG2-conj": "PIG, exposure in shape", "NB1-leaf": "NB, leaf-specific",
}
FROZEN = {"NB1", "PIG1-frozen", "NB1-stump", "PIG1-frozen-stump"}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"


def style(m):
    base = m.replace("-stump", "")
    return dict(color=COLOR[base], linestyle="--" if base in FROZEN else "-")


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", os.path.join(FIG, name))


def label_end(ax, x, y, text, color, dx=0.03, **kw):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                ha="left", fontsize=8, color=INK2, **kw)


def spread(ys, min_gap):
    """Shift label positions so that consecutive ones are at least min_gap apart,
    moving as little as possible (one pass up, one pass down)."""
    order = np.argsort(ys)
    y = np.array(ys, dtype=float)[order]
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + min_gap)
    # recentre so the block is not pushed only upward
    y -= (y.mean() - np.mean(ys))
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + min_gap)
    out = np.empty_like(y); out[order] = y
    return out


def label_ends(ax, x_end, x_text, ys, texts, min_gap):
    """Direct labels at the right end of lines, spread apart vertically; a thin
    leader from the line end to the label when the label had to move."""
    pos = spread(ys, min_gap)
    for y, p, t in zip(ys, pos, texts):
        if abs(p - y) > min_gap * 0.3:
            ax.plot([x_end, x_text * 0.985], [y, p], color="#c3c2b7", linewidth=0.5, clip_on=False)
        ax.annotate(t, (x_text, p), va="center", ha="left", fontsize=8, color=INK2,
                    annotation_clip=False)


# ----------------------------------------------------------------------------
def fig_occam():
    p = os.path.join(DATA, "results_occam.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    med = df.groupby(["leaf", "n"]).gain.median().unstack()
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.grid(False); ax.grid(True, **GRID_KW)
    ns = np.array(med.columns, dtype=float)
    order = ["Poisson", "PIG1-common", "PIG1-conj", "NB1", "PIG1-frozen"]
    ends, texts = [], []
    for m in order:
        y = med.loc[m].values
        ax.plot(ns, y, marker="o", markersize=3, **style(m))
        s, c = np.polyfit(np.log(ns), y, 1)
        ends.append(y[-1]); texts.append(f"{LABEL[m]}  ({s:+.2f})")
    ax.set_xscale("log")
    label_ends(ax, ns[-1] * 1.03, ns[-1] * 1.14, ends, texts, min_gap=0.36)
    # reference slopes, anchored at the lower left, away from the data
    x0, y0 = ns[0], -1.55
    for slope, txt in ((-0.5, r"slope $-1/2$"), (-1.0, r"slope $-1$")):
        xx = ns[:4]
        ax.plot(xx, y0 + slope * np.log(xx / x0), color=MUTED, linewidth=0.7, linestyle=":")
        ax.annotate(txt, (xx[-1], y0 + slope * np.log(xx[-1] / x0)), xytext=(4, -2),
                    textcoords="offset points", va="top", fontsize=7.5, color=MUTED)
    ax.set_xticks(ns); ax.set_xticklabels([f"{int(n):,}" for n in ns])
    ax.set_xlabel("policies in the null sample, $n$")
    ax.set_ylabel("median log Bayes factor,\nbest spurious split vs root")
    ax.axhline(0, color="#c3c2b7", linewidth=0.6)
    ax.set_xlim(ns[0] * 0.9, ns[-1] * 4.6)
    savefig(fig, "fig_occam.pdf")


# ----------------------------------------------------------------------------
def fig_seeded():
    p = os.path.join(DATA, "results_full.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    sub = df[df.regime == "R2_insurance"]
    g = sub.groupby(["leaf", "n"]).post_leaves_mean.mean().unstack()
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.grid(False); ax.grid(True, **GRID_KW)
    ns = np.array(g.columns, dtype=float)
    series = [("PIG1-conj", "PIG, leaf-specific, seeded"),
              ("NB1", "NB, frozen, seeded"), ("PIG1-frozen", "PIG, frozen, seeded"),
              ("NB1-stump", "NB, frozen, from the stump"),
              ("PIG1-frozen-stump", "PIG, frozen, from the stump")]
    ends, texts = [], []
    for m, txt in series:
        y = g.loc[m].values
        st = style(m)
        if m.endswith("stump"):
            st["linestyle"] = ":"
        ax.plot(ns, y, marker="o", markersize=3, **st)
        ends.append(y[-1]); texts.append(txt)
    ax.set_xscale("log")
    label_ends(ax, ns[-1] * 1.03, ns[-1] * 1.14, ends, texts, min_gap=0.26)
    ax.axhline(3, color=MUTED, linewidth=0.7, linestyle="-")
    ax.annotate("true partition: 3 leaves", (ns[0] * 1.6, 3), xytext=(0, -9), textcoords="offset points",
                fontsize=7.5, color=MUTED)
    ax.set_xticks(ns); ax.set_xticklabels([f"{int(n):,}" for n in ns])
    ax.set_xlabel("policies, $n$   (insurance-frequency regime, three true cells)")
    ax.set_ylabel("posterior mean number of leaves")
    ax.set_ylim(0.8, 4.2)
    ax.set_xlim(ns[0] * 0.9, ns[-1] * 4.5)
    savefig(fig, "fig_seeded.pdf")


# ----------------------------------------------------------------------------
def fig_tau_pi():
    p = os.path.join(DATA, "results_cell_term.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    # The EXACT large-n limit under the closing rule (run_stop_limit_exact.py).
    # v3/v4 plotted ``tau_formula`` -- the leading-order display of Remark stop --
    # under the label "limit".  They are not the same thing: at pi = 0.05 the
    # display is 0.2033 against an exact 0.2082, 2.3% apart.
    pe = os.path.join(DATA, "results_stop_limit_exact.csv")
    ex = pd.read_csv(pe) if os.path.exists(pe) else None
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.9), sharey=True)
    for ax, kind, title in zip(axes, ("uniform", "portfolio"),
                               ("exposures uniform on $(0.2,1)$", "exposures of the portfolio")):
        ax.grid(False); ax.grid(True, **GRID_KW)
        # with frailty: the limit of Remark stop, and cells of 4,000 (median, 10-90% band)
        s = df[(df.mechanism == "pig1") & (df.exposure == kind)].sort_values("pi")
        pi = s.pi.values; m = pi > 0
        c = COLOR["PIG1-frozen"]
        ax.fill_between(pi, s.tauhat_q10.values, s.tauhat_q90.values, color=c, alpha=0.18, linewidth=0,
                        label="cells of 4,000: 10–90%")
        ax.plot(pi, s.tauhat_median.values, color=c, marker="o", markersize=3.4, linewidth=0, label="cells of 4,000: median", zorder=5)
        if ex is not None:
            e = ex[(ex.mechanism == "pig1") & (ex.exposure == kind) & (ex.pi > 0)].sort_values("pi")
            ax.plot(e.pi.values, e.tau_limit_exact.values, color=c, linewidth=1.2,
                    label=r"exact limit, $\tau=2$")
            ax.plot(pi[m], s.tau_formula.values[m], color=c, linewidth=1.0, linestyle=(0, (4, 2)),
                    label=r"leading order, $\tau=2$")
        else:
            ax.plot(pi[m], s.tau_formula.values[m], color=c, linewidth=1.2,
                    label=r"leading order, $\tau=2$")
        # without frailty: the limit and the medians only
        s0 = df[(df.mechanism == "poisson") & (df.exposure == kind)].sort_values("pi")
        pi0 = s0.pi.values; m0 = pi0 > 0
        if ex is not None:
            e0 = ex[(ex.mechanism == "poisson") & (ex.exposure == kind) & (ex.pi > 0)].sort_values("pi")
            ax.plot(e0.pi.values, e0.tau_limit_exact.values, color=COLOR["Poisson"], linewidth=1.0,
                    linestyle="--", label=r"exact limit, no frailty ($\tau=\infty$)")
        else:
            ax.plot(pi0[m0], s0.tau_formula.values[m0], color=COLOR["Poisson"], linewidth=1.0,
                    linestyle="--", label=r"leading order, no frailty ($\tau=\infty$)")
        ax.plot(pi0[m0], s0.tauhat_median.values[m0], color=COLOR["Poisson"], marker="s", markersize=2.8,
                linewidth=0, label="cells, no frailty")
        ax.axhline(2, color=MUTED, linewidth=0.7)
        ax.set_yscale("log")
        ax.set_xlabel(r"closing probability $\pi$")
        ax.set_title(title, fontsize=8.5, color=INK2)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.5])
    axes[0].set_ylabel(r"frozen shape $\widehat\tau$")
    axes[1].annotate(r"true $\tau=2$", (0.5, 2), xytext=(0, 3), textcoords="offset points",
                     ha="right", fontsize=7.5, color=MUTED)
    for ax in axes:
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
        ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.2, handlelength=1.6, columnspacing=1.2,
               bbox_to_anchor=(0.5, -0.16))
    savefig(fig, "fig_tau_pi.pdf")


# ----------------------------------------------------------------------------
def fig_exposure():
    p = os.path.join(DATA, "data_mtpl_r1.npz")
    if not os.path.exists(p):
        return
    d = np.load(p, allow_pickle=True)
    v = np.concatenate([d["vtr"], d["vte"]]); N = np.concatenate([d["Ntr"], d["Nte"]])
    lam = N.sum() / v.sum()
    # bins: days at the short end, then quantiles; the full-year point alone
    edges = np.array([0, 2/365, 4/365, 7/365, 11/365, 15/365, 22/365, 30/365, 45/365, 60/365,
                      0.25, 0.33, 0.42, 0.5, 0.58, 0.67, 0.75, 0.83, 0.92, 0.999, 1.0001])
    xs, ys, ws = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (v > lo) & (v <= hi)
        if m.sum() < 200:
            continue
        xs.append(np.exp(np.mean(np.log(v[m])))); ys.append(N[m].sum() / v[m].sum()); ws.append(m.sum())
    xs, ys, ws = map(np.array, (xs, ys, ws))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.4, 3.6), sharex=True,
                                  gridspec_kw=dict(height_ratios=(3, 1), hspace=0.08))
    for a in (ax, ax2):
        a.grid(False); a.grid(True, **GRID_KW)
    ax.plot(xs, ys, marker="o", markersize=3.5, color=COLOR["Poisson"], linewidth=1.2)
    ax.axhline(lam, color=MUTED, linewidth=0.7)
    ax.annotate(f"whole portfolio: {lam:.3f} per year", (1/365, lam), xytext=(0, -9), textcoords="offset points",
                ha="left", fontsize=7.5, color=MUTED)
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_ylabel("recorded claims per\npolicy-year in the bin")
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0]); ax.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1.0"])
    for x, y, txt in ((xs[0], ys[0], f"{ys[0]:.2f}"), (xs[-1], ys[-1], f"{ys[-1]:.3f}")):
        ax.annotate(txt, (x, y), xytext=(6, 2), textcoords="offset points", fontsize=7.5, color=INK2)
    # exposure histogram on the same log axis
    hb = np.logspace(np.log10(1/365), 0, 40)
    cnt, _ = np.histogram(v[v < 0.999], bins=hb)
    ax2.bar(hb[:-1], cnt / len(v), width=np.diff(hb), align="edge", color="#9ec5f4", linewidth=0)
    ax2.bar([0.999], [np.mean(v >= 0.999)], width=0.08, align="center", color="#256abf", linewidth=0)
    ax2.annotate("exactly one year: 25%", (0.93, np.mean(v >= 0.999)), xytext=(-4, -2), textcoords="offset points",
                 ha="right", va="top", fontsize=7.5, color=INK2)
    ax2.set_ylabel("share of\npolicies")
    ax2.set_xlabel("recorded exposure (years, log scale)")
    ax2.set_xticks([1/365, 7/365, 30/365, 0.25, 0.5, 1.0])
    ax2.set_xticklabels(["1 day", "1 week", "1 month", "3 months", "6 months", "1 year"])
    ax2.set_ylim(0, 0.27)
    savefig(fig, "fig_exposure.pdf")


# ----------------------------------------------------------------------------
def fig_leaf_tau():
    p1 = os.path.join(DATA, "leafwise_data_r1.csv")
    if not os.path.exists(p1):
        return
    p2 = os.path.join(DATA, "leafwise_data_fy1.csv")
    panels = [(p1, "all policies (610,192 in the learning set)")]
    if os.path.exists(p2):
        panels.append((p2, "full-year policies only (152,406)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 if len(panels) > 1 else 5.4, 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (p, title) in zip(axes, panels):
        L = pd.read_csv(p)
        s = L[L.model == "PIG1-conj"].sort_values("n", ascending=False).reset_index(drop=True)
        x = np.arange(len(s))
        ax.grid(False); ax.grid(True, **GRID_KW)
        ax.vlines(x, s.disp_q10, s.disp_q90, color=COLOR["PIG1-conj"], linewidth=1.6, alpha=0.85)
        ax.plot(x, s.disp_mean, linewidth=0, marker="_", markersize=6, color=COLOR["PIG1-conj"])
        mom = s.moment_est.where(~s.moment_undefined.astype(bool))
        ax.plot(x, mom, linewidth=0, marker="o", markersize=3.2, color=COLOR["PIG1-frozen"])
        und = s.moment_undefined.astype(bool).values
        if und.any():
            ax.plot(x[und], np.full(und.sum(), 20.0), linewidth=0, marker="^", markersize=3.5,
                    color=COLOR["PIG1-frozen"], clip_on=False)
        ax.axhline(2.0, color=MUTED, linewidth=0.7)
        ax.set_yscale("log")
        ax.set_xlabel(f"the {len(s)} leaves of the selected tree, largest first", fontsize=8)
        ax.set_title(title, fontsize=8.5, color=INK2)
        ax.set_xticks([])
    axes[0].set_ylabel(r"shape $\tau_A$ of the leaf")
    axes[0].annotate("prior mean 2", (0, 2.0), xytext=(2, 3), textcoords="offset points", fontsize=7.5, color=MUTED)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR["PIG1-conj"], linewidth=1.6, label="conjugate leaf: posterior 10–90%"),
               Line2D([], [], color=COLOR["PIG1-frozen"], linewidth=0, marker="o", markersize=3.2,
                      label=r"moment estimator $\widehat\tau_A$ on the same cell"),
               Line2D([], [], color=COLOR["PIG1-frozen"], linewidth=0, marker="^", markersize=3.5,
                      label="undefined")]
    for ax in axes:
        ax.set_ylim(0.012, 30)
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
        ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.2, handlelength=1.4,
               columnspacing=1.2, bbox_to_anchor=(0.5, -0.12))
    savefig(fig, "fig_leaf_tau.pdf")


# ----------------------------------------------------------------------------
def fig_regimes():
    p_new = os.path.join(DATA, "results_exposure.csv")
    p_old = os.path.join(DATA, "results_full.csv")
    if not (os.path.exists(p_new) and os.path.exists(p_old)):
        return
    parts = [pd.read_csv(p_old), pd.read_csv(p_new)]
    for extra in ("results_full_nbleaf.csv", "results_exposure_nbleaf.csv"):
        q = os.path.join(DATA, extra)
        if os.path.exists(q):
            parts.append(pd.read_csv(q))
    df = pd.concat(parts, ignore_index=True)
    # the PIG mechanism alone: it is the one with a true tau = 2 to compare the fitted shape
    # against, and it is what the caption and Section 3 quote.
    df = df[(df.seeded == 1) & (df.n == 4000) & (df.mechanism == "pig1")
            & df.regime.isin(["R2_insurance", "R5_terminate", "R6_portfolio"])]
    df = df.drop_duplicates(subset=["regime", "leaf", "rep"])
    leaves = ["Poisson", "NB1", "NB1-common", "PIG1-frozen", "PIG1-conj", "PIG1-common", "NB1-leaf"]
    leaves = [m for m in leaves if (df.leaf == m).any()]
    regs = [("R2_insurance", "R2, no records closed"), ("R5_terminate", r"R5, closed at a claim, $\pi=0.2$"),
            ("R6_portfolio", "R6, R5 with the portfolio's exposures")]
    # staggered tick labels: every second one a line lower, so that neighbours never touch
    short = {"Poisson": "Poisson", "NB1": "\nNB frozen", "NB1-common": "\n\nNB common",
             "PIG1-frozen": "PIG frozen", "PIG1-conj": "\nPIG leaf", "PIG1-common": "\n\nPIG common",
             "NB1-leaf": "NB leaf"}
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.9))
    metrics = [("disp_median", "fitted shape (median over leaves)", True),
               ("balance", "balance of the fitted total", False),
               ("nll_pp", "held-out score (nats/policy)", False)]
    for ax, (col, ylab, log) in zip(axes, metrics):
        ax.grid(False); ax.grid(True, **GRID_KW)
        for j, (rg, _) in enumerate(regs):
            for i, m in enumerate(leaves):
                s = df[(df.regime == rg) & (df.leaf == m)][col]
                if col == "disp_median" and m == "Poisson":
                    continue
                y = s.median()
                x = i + (j - 1) * 0.24
                ax.plot(x, y, marker=["o", "s", "^"][j], markersize=3.6,
                        color=COLOR[m], linewidth=0, alpha=0.95)
                if col != "nll_pp":
                    lo, hi = s.quantile(.25), s.quantile(.75)
                    if log and hi > 40:       # the undefined estimator is recorded as 1e4
                        ax.vlines(x, lo, 40, color=COLOR[m], linewidth=0.8, alpha=0.6)
                        ax.plot(x, 40, marker="^", markersize=2.6, color=COLOR[m], linewidth=0, clip_on=False)
                    else:
                        ax.vlines(x, lo, hi, color=COLOR[m], linewidth=0.8, alpha=0.6)
        ax.set_xticks(range(len(leaves)))
        ax.set_xticklabels([short[m] for m in leaves], fontsize=6.2, linespacing=1.0)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_ylabel(ylab, fontsize=8)
        if log:
            ax.set_yscale("log"); ax.set_ylim(0.03, 40); ax.axhline(2.0, color=MUTED, linewidth=0.7)
            ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
            from matplotlib.ticker import NullLocator
            ax.yaxis.set_minor_locator(NullLocator())
        if col == "balance":
            ax.axhline(1.0, color=MUTED, linewidth=0.7)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=INK2, linewidth=0, marker=mk, markersize=3.6, label=lab)
               for mk, (_, lab) in zip(["o", "s", "^"], regs)]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    savefig(fig, "fig_regimes.pdf")


if __name__ == "__main__":
    want = os.environ.get("FIGURES")
    want = set(want.split(",")) if want else None
    for name, fn in [("occam", fig_occam), ("seeded", fig_seeded), ("tau_pi", fig_tau_pi),
                     ("exposure", fig_exposure), ("leaf_tau", fig_leaf_tau), ("regimes", fig_regimes)]:
        if want is None or name in want:
            fn()
