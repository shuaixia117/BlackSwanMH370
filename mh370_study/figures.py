"""论文图形：图 3-1 数据覆盖热力图、图 4-1 CAAR 路径、DCC 路径、VaR 边界与覆盖率、功效森林图。
Figures: data-coverage heatmap (Fig. 3-1), CAAR paths (Fig. 4-1), DCC path, VaR boundaries and
coverage, and the power forest plot.
"""

from __future__ import annotations

import itertools
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .data_alignment import DataAligner  # noqa: E402
from .config import EVENT_DATE, MH17_DATE  # noqa: E402
from .contagion_tests import DccConfig, DccFdrEngine  # noqa: E402
from .garch_var import GarchVarEngine  # noqa: E402
from .stats_utils import market_region_of  # noqa: E402

# 上市地区域 → 图中三大市场 / listing-market region → the figure's three macro regions
MACRO = {"Asia": "1_Asia-Pacific", "Oceania": "1_Asia-Pacific", "Europe": "2_Europe", "Americas": "3_North America"}


def coverage_heatmap(companies_dir: Path, out_png: Path) -> None:
    """图 3-1：公司 × 交易日可得性热力图，展示跨市场非同步交易。
    Figure 3-1: firm × trading-day availability heatmap illustrating non-synchronous trading.
    """

    # 按上市地（交易日历）分组，ADR 归北美 / grouped by listing market (trading calendar); ADRs count as North America
    rows = []
    for f in sorted(companies_dir.glob("*.csv")):
        d = pd.read_csv(f, usecols=["date", "ticker", "country_or_region", "exchange"], parse_dates=["date"])
        exchange = d["exchange"].iloc[0]
        rows.append((MACRO[market_region_of(exchange, d["country_or_region"].iloc[0])], exchange, d["ticker"].iloc[0], set(d["date"])))
    all_dates = pd.DatetimeIndex(sorted(set().union(*[r[3] for r in rows])))
    pos = {dt: i for i, dt in enumerate(all_dates)}
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    M = np.zeros((len(rows), len(all_dates)), dtype=np.int8)
    for i, (mname, _r, _t, dates) in enumerate(rows):
        M[i, [pos[dt] for dt in dates if dt in pos]] = int(mname[0])

    def nearest(t):
        return int(np.argmin(np.abs(all_dates - pd.Timestamp(t))))

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(M, aspect="auto", cmap=ListedColormap(["white", "#2c7fb8", "#d95f0e", "#31a354"]), vmin=0, vmax=3, interpolation="nearest")
    ax.axvline(nearest(EVENT_DATE), color="red", lw=1.3)
    ax.axvline(nearest(MH17_DATE), color="black", lw=1.0, ls="--")
    ax.text(nearest(EVENT_DATE) - 7, 1.5, "MH370", color="red", rotation=90, va="top", ha="right", fontsize=8)
    ax.text(nearest(MH17_DATE) + 7, 1.5, "MH17", color="black", rotation=90, va="top", ha="left", fontsize=8)
    years = pd.date_range(all_dates.min().normalize().replace(month=1, day=1), all_dates.max(), freq="YS")
    ax.set_xticks([nearest(y) for y in years])
    ax.set_xticklabels([y.year for y in years])
    start, blocks = 0, []
    for mname, grp in itertools.groupby(rows, key=lambda r: r[0]):
        n = len(list(grp))
        blocks.append((start, start + n, mname))
        start += n
    for s, _e, _m in blocks:
        if s > 0:
            ax.axhline(s - 0.5, color="black", lw=0.8)
    ax.set_yticks([(s + e) / 2 - 0.5 for s, e, _ in blocks])
    ax.set_yticklabels([m.split("_", 1)[1] for _, _, m in blocks], rotation=90, va="center")
    ax.set_ylabel(f"Firms (grouped by listing-market region, n={len(rows)})")
    ax.set_xlabel("Trading calendar (2012-2016)")
    ax.set_title("Data coverage: firm x trading-day availability", pad=12)
    ax.legend(
        handles=[Patch(facecolor="#2c7fb8", label="Asia-Pacific"), Patch(facecolor="#d95f0e", label="Europe"), Patch(facecolor="#31a354", label="North America"), Patch(facecolor="white", edgecolor="gray", label="No trading / missing")],
        loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False,
    )
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def caar_paths(caar_overall: pd.DataFrame, caar_groups: pd.DataFrame, out_png: Path) -> None:
    """图 4-1：事件时间 CAAR 与 95% 置信带，叠加高/低暴露组。
    Figure 4-1: event-time CAAR with a 95% band, plus high/low exposure groups.
    """
    if caar_overall.empty:
        return
    tau, mean, se = caar_overall["tau"], caar_overall["CAAR"], caar_overall["SE_CAAR"]
    plt.figure(figsize=(11, 5))
    plt.plot(tau, mean, color="black", linewidth=1.4, label=f"All firms (N={int(caar_overall['N'].iloc[0])})")
    plt.fill_between(tau, mean - 1.96 * se, mean + 1.96 * se, color="black", alpha=0.15, label="95% band")
    for group, color in (("treated_high_exposure", "firebrick"), ("control_lower_exposure", "steelblue")):
        sub = caar_groups[caar_groups["group"] == group] if not caar_groups.empty else pd.DataFrame()
        if len(sub):
            plt.plot(sub["tau"], sub["CAAR"], color=color, linewidth=1.1, label=f"{group} (N={int(sub['N'].iloc[0])})")
    plt.axvline(0, color="red", linestyle="--", linewidth=0.8, label="MH370")
    plt.axhline(0, color="gray", linewidth=0.6)
    plt.title("Event-time cumulative average abnormal return (CAAR)")
    plt.xlabel("Event time tau (trading days)")
    plt.ylabel("CAAR")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def var_boundary(asset_returns: pd.DataFrame, out_png: Path, engine: GarchVarEngine, ticker: str = "AIRPORT.KL") -> None:
    """图 7-1：已实现收益与 GARCH 样本外 VaR 边界（复用 GARCH 缓存）。
    Figure 7-1: realised returns versus GARCH out-of-sample VaR boundaries (reuses the GARCH cache).
    """
    t = ticker if ticker in asset_returns.columns else asset_returns.columns[0]
    x = asset_returns[t].dropna().astype(float)
    selected, _c, _r = engine.fit_asset(t, x)
    sigma_in = pd.Series(np.asarray(selected["res"].conditional_volatility, dtype=float) / 100.0, index=x.index)
    # 样本内 95% 边界：用所选分布的分位数与均值，而非正态 1.645 / in-sample 95% bound from the selected distribution's quantile and mean
    mu_in = float(selected["res"].params.get("mu", 0.0)) / 100.0
    q05 = engine._distribution_quantile(selected, 0.05)
    paths, _resid, oos_idx, _ = engine._rolling_oos_forecasts(x, (0.05, 0.01))
    v95, v99 = pd.Series(paths[0.05], index=oos_idx), pd.Series(paths[0.01], index=oos_idx)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(x.index, x, label=f"{t} log return", linewidth=0.6, color="steelblue", alpha=0.7)
    ax.plot(x.index, mu_in + q05 * sigma_in, label=f"In-sample 95% conditional bound (GARCH, {selected['dist']})", linewidth=0.8, color="gray", alpha=0.55)
    ax.plot(v95.index, -v95, label="OOS 95% VaR (GARCH)", linewidth=1.1, color="darkorange")
    ax.plot(v99.index, -v99, label="OOS 99% VaR (GARCH)", linewidth=1.1, color="firebrick", linestyle="--")
    aligned = x.loc[oos_idx]
    br = aligned[aligned < -v95.reindex(aligned.index)]
    ax.scatter(br.index, br.values, color="darkorange", s=12, zorder=5, label=f"95% VaR breaches (n={len(br)})")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title(f"Realized returns versus GARCH(1,1) OOS VaR boundaries\n(OOS expanding-window, burn-in = {engine.config.oos_burn_in} obs.)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily log return")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def var_coverage(table_b: pd.DataFrame, out_png: Path) -> None:
    """图 7-2：多水平 VaR 实际与名义突破率 / Figure 7-2: observed vs nominal exceedance rates."""
    data = table_b.dropna(subset=["OOS_T", "Failures"])
    levels = sorted(data["VaR_Level"].dropna().unique())
    if not levels:
        return
    expected = [1.0 - lv for lv in levels]
    observed = [data[data["VaR_Level"] == lv]["Failures"].sum() / data[data["VaR_Level"] == lv]["OOS_T"].sum() for lv in levels]
    x, w = np.arange(len(levels)), 0.38
    plt.figure(figsize=(8, 5))
    plt.bar(x - w / 2, expected, w, color="gray", label="Expected (nominal tail)")
    plt.bar(x + w / 2, observed, w, color="firebrick", label="Observed (pooled)")
    plt.xticks(x, [f"VaR {lv:g}" for lv in levels])
    plt.ylabel("Exceedance rate")
    plt.title("Multi-level VaR coverage: observed vs expected")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def power_forest(power: pd.DataFrame, out_png: Path) -> None:
    """图 8-1：MDE 与合理效应量对照 / Figure 8-1: MDE versus plausible effect sizes."""
    data = power.dropna(subset=["MDE_80pct", "plausible"]).reset_index(drop=True)
    if data.empty:
        return
    y = np.arange(len(data))
    plt.figure(figsize=(10, max(6, 0.4 * len(data) + 1.5)))
    for i, (m, p) in enumerate(zip(data["MDE_80pct"], data["plausible"])):
        plt.plot([min(m, p), max(m, p)], [i, i], color="gray", linewidth=0.8, zorder=1)
    plt.scatter(data["MDE_80pct"], y, color="firebrick", zorder=3, label="MDE@80%")
    plt.scatter(data["plausible"], y, color="steelblue", marker="s", zorder=3, label="Plausible effect")
    dup = data["target"].duplicated(keep=False)
    labels = [f"{t} [{e}]" if d else str(t) for t, e, d in zip(data["target"], data["estimator"], dup)]
    plt.yticks(y, [lab[:48] for lab in labels], fontsize=7)
    plt.xlabel("Effect size")
    plt.title("Detectability: MDE@80% vs plausible effect")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def dcc_path(residuals: pd.DataFrame, out_png: Path, event_date: str, pair: tuple[str, str] | None = None, alignment_for=None, pairs: list[tuple[str, str]] | None = None) -> None:
    """图 5-1：核心资产对的 DCC 条件相关路径。
    Figure 5-1: DCC conditional-correlation path of a core pair.

    依次尝试 pair、pairs（核心资产对列表），取第一个可拟合的；两者都未给出时才退回全部组合。
    Tries `pair`, then `pairs` (the core-pair list) in order and plots the first fittable one;
    falls back to all combinations only when neither is given.
    """
    if residuals.shape[1] < 2:
        return
    dcc = DccFdrEngine(DccConfig(event_date=event_date))
    rule = alignment_for or (lambda a, b: "overlap2")
    if pair:
        candidates = [pair]
    elif pairs:
        candidates = [p for p in pairs if p[0] in residuals.columns and p[1] in residuals.columns]
    else:
        candidates = list(combinations(residuals.columns, 2))
    for p in candidates:
        try:
            aligned = DataAligner.pair_align(residuals[p[0]], residuals[p[1]], mode=rule(p[0], p[1]))
            if len(aligned) < 100:
                continue
            rho = dcc.fit_pair(aligned["left"], aligned["right"])[0]
        except Exception:
            continue
        plt.figure(figsize=(11, 5))
        plt.plot(aligned.index, rho, label=f"{p[0]}-{p[1]} DCC correlation", linewidth=1.0)
        plt.axvline(pd.Timestamp(event_date), color="red", linestyle="--", label="MH370 event")
        plt.axvline(pd.Timestamp(MH17_DATE), color="black", linestyle=":", label="MH17 (confounding)")
        plt.title(f"Pairwise DCC conditional correlation: {p[0]} - {p[1]} ({rule(p[0], p[1])})")
        plt.xlabel("Date")
        plt.ylabel("Conditional correlation")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_png, dpi=200)
        plt.close()
        return
