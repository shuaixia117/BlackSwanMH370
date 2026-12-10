"""论文图形：图 3-1 数据覆盖热力图、图 4-1 CAAR 路径、DCC 路径、VaR 边界与覆盖率、功效森林图。
Figures: data-coverage heatmap (Fig. 3-1), CAAR paths (Fig. 4-1), DCC path, VaR boundaries and
coverage, and the power forest plot.

所有图共用一套配色与样式（与 README 横幅一致），标签使用可读名称，时间序列图统一标出 MH370 与 MH17。
All figures share one palette and style (matching the README banner), use readable labels, and
mark both MH370 and MH17 on every time-series chart.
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
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from .data_alignment import DataAligner  # noqa: E402
from .config import EVENT_DATE, MH17_DATE  # noqa: E402
from .contagion_tests import DccConfig, DccFdrEngine  # noqa: E402
from .garch_var import GarchVarEngine  # noqa: E402
from .stats_utils import market_region_of  # noqa: E402

# ---- 配色与样式 / palette and style -------------------------------------------------
NAVY, BLUE, SKY = "#0d2a4d", "#3b6fb6", "#8fb8ec"
CORAL, GOLD, GREY, INK, MUTED = "#e05252", "#d99a00", "#8a94a6", "#1f2937", "#6b7280"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#c7cdd6",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e8ebf0",
    "grid.linewidth": 0.8,
    "xtick.color": "#4b5563",
    "ytick.color": "#4b5563",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

# 上市地区域 → 图中三大市场 / listing-market region → the figure's three macro regions
MACRO = {"Asia": "1_Asia-Pacific", "Oceania": "1_Asia-Pacific", "Europe": "2_Europe", "Americas": "3_North America"}
REGION_COLORS = [BLUE, GOLD, CORAL]  # Asia-Pacific, Europe, North America

# GARCH 分布的显示名 / display names of GARCH innovation distributions
DIST_LABEL = {"normal": "normal", "studentst": "Student-t", "skewt": "skewed t"}

# 功效表目标的可读名称 / readable names for power-table targets
POWER_LABEL = {
    "aggregate_CAR_long": "CAR [−5,+30]",
    "aggregate_CAR_post120": "CAR [+1,+120] (spans MH17)",
    "exposure_gradient_long": "Exposure-gradient slope",
    "size_moderation_AVR": "logAVR60 regression",
    "size_contrast_CAR_within_airport": "Size contrast in CAR: airports",
    "size_contrast_CAR_within_tourism_hotel": "Size contrast in CAR: hotels and tourism",
    "aggregate_logAVR_60": "Mean logAVR, 60 days",
    "volatility_DiD_logAVR_60": "Volatility DiD, 60 days",
    "dcc_shift_intra_region_high_corr": "DCC shift, intra-region pair",
    "dcc_shift_cross_region_low_corr": "DCC shift, cross-region pair",
}
ESTIMATOR_LABEL = {
    "Plain_CS": "Plain-CS", "BMP": "BMP", "ADJ_BMP": "ADJ-BMP",
    "size_main_logAVR60": "size main effect", "size_x_exposure_logAVR60": "size × exposure",
}
VERDICT_STYLE = {
    "SIGNIFICANT_EFFECT": (GOLD, "Significant effect"),
    "INFORMATIVE_NULL": (BLUE, "Informative null"),
    "UNDERPOWERED": (CORAL, "Underpowered"),
}


def _title(ax, title: str, subtitle: str | None = None) -> None:
    """左对齐标题加灰色副标题 / left-aligned title with a grey subtitle."""
    ax.set_title(title, pad=24 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom", ha="left")


def _mark(ax, x, label: str, color: str, ls: str, ha: str = "left", y: float = 0.98, boxed: bool = False) -> None:
    """在 x 处画竖线并在顶部标注 / vertical marker line with a label near the top."""
    ax.axvline(x, color=color, ls=ls, lw=1.3, zorder=3)
    pad = " " if ha == "left" else ""
    ax.text(x, y, f"{pad}{label}{'' if ha == 'left' else ' '}", transform=ax.get_xaxis_transform(),
            color=color, fontsize=8.5, fontweight="bold", va="top", ha=ha, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9) if boxed else None)


def _mark_events(ax, event=EVENT_DATE, mh17=MH17_DATE) -> None:
    """时间轴图标出 MH370 与 MH17 / mark MH370 and MH17 on a date axis."""
    _mark(ax, pd.Timestamp(event), "MH370", GOLD, "--", ha="right")
    _mark(ax, pd.Timestamp(mh17), "MH17", GREY, ":")


def firm_names(companies_dir: Path) -> dict[str, str]:
    """代码 → 公司名（取自价格文件）/ ticker → company name, read from the price files."""
    names = {}
    for f in sorted(Path(companies_dir).glob("*.csv")):
        d = pd.read_csv(f, usecols=["ticker", "company_name"], nrows=1)
        names[str(d["ticker"].iloc[0])] = str(d["company_name"].iloc[0])
    return names


def event_time_of(companies_dir: Path, event_date: str, date: str) -> int | None:
    """某日期在各公司本地交易日历上的事件时间 τ 的中位数（该日或之后的首个交易日）。
    Median event time τ of a date across firms' local trading calendars (first trading day on or after it).
    """
    ev, target, taus = pd.Timestamp(event_date), pd.Timestamp(date), []
    for f in sorted(Path(companies_dir).glob("*.csv")):
        d = pd.DatetimeIndex(pd.read_csv(f, usecols=["date"], parse_dates=["date"])["date"]).sort_values()
        if (d >= ev).any() and (d >= target).any():
            taus.append(int(d.searchsorted(target)) - int(d.searchsorted(ev)))
    return int(np.median(taus)) if taus else None


def _save(fig, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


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

    fig, ax = plt.subplots(figsize=(12, 7.5))
    ax.grid(False)
    ax.imshow(M, aspect="auto", cmap=ListedColormap(["white", *REGION_COLORS]), vmin=0, vmax=3, interpolation="nearest")
    _mark(ax, nearest(EVENT_DATE), "MH370", INK, "--", ha="right", y=0.985, boxed=True)
    _mark(ax, nearest(MH17_DATE), "MH17", INK, ":", y=0.985, boxed=True)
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
            ax.axhline(s - 0.5, color="white", lw=2.5)
    ax.set_yticks([(s + e) / 2 - 0.5 for s, e, _ in blocks])
    ax.set_yticklabels([f"{m.split('_', 1)[1]}\n{e - s} firms" for s, e, m in blocks], fontsize=10)
    ax.tick_params(axis="y", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Trading calendar")
    _title(ax, f"Data coverage across {len(rows)} firms",
           "Each row is a firm and each column a trading day; white gaps are local holidays or missing prices")
    ax.legend(
        handles=[Patch(facecolor=c, label=lab) for c, lab in zip(REGION_COLORS, ("Asia-Pacific", "Europe", "North America"))]
        + [Patch(facecolor="white", edgecolor=GREY, label="No trading / missing")],
        loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4,
    )
    _save(fig, out_png)


def caar_paths(caar_overall: pd.DataFrame, caar_groups: pd.DataFrame, out_png: Path,
               mh17_tau: int | None = None, confirmatory_end: int = 60) -> None:
    """图 4-1：事件时间 CAAR 与 95% 置信带，叠加高/低暴露组；标出 MH17 并把 +60 之后标为仅供参考。
    Figure 4-1: event-time CAAR with a 95% band plus high/low exposure groups; marks MH17 and
    shades the span beyond +60 as reference only.
    """
    if caar_overall.empty:
        return
    tau, mean, se = caar_overall["tau"], caar_overall["CAAR"], caar_overall["SE_CAAR"]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    if confirmatory_end is not None and tau.max() > confirmatory_end:
        ax.axvspan(confirmatory_end, tau.max(), color="#f1f3f6", zorder=0, lw=0)
        ax.text(tau.max(), 0.02, f"beyond +{confirmatory_end}: reference only ", transform=ax.get_xaxis_transform(),
                ha="right", va="bottom", color=MUTED, fontsize=8.5, style="italic")
    ax.fill_between(tau, mean - 1.96 * se, mean + 1.96 * se, color=NAVY, alpha=0.12, lw=0,
                    label="95% band (no cross-sectional correction)")
    ax.plot(tau, mean, color=NAVY, lw=2.2, label=f"All firms (N={int(caar_overall['N'].iloc[0])})")
    group_style = {"treated_high_exposure": (CORAL, "High-exposure airlines"), "control_lower_exposure": (BLUE, "Other firms")}
    for group, (color, label) in group_style.items():
        sub = caar_groups[caar_groups["group"] == group] if not caar_groups.empty else pd.DataFrame()
        if len(sub):
            ax.plot(sub["tau"], sub["CAAR"], color=color, lw=1.6, label=f"{label} (N={int(sub['N'].iloc[0])})")
    ax.axhline(0, color=GREY, lw=0.9)
    _mark(ax, 0, "MH370", GOLD, "--")
    if mh17_tau is not None and tau.min() <= mh17_tau <= tau.max():
        _mark(ax, mh17_tau, f"MH17 (τ≈{mh17_tau})", GREY, ":", ha="right")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(tau.min(), tau.max())
    ax.set_xlabel("Trading days relative to the event (τ)")
    ax.set_ylabel("CAAR")
    _title(ax, "Cumulative average abnormal return around MH370",
           f"Market-model abnormal returns, τ = {int(tau.min())} … +{int(tau.max())}".replace("= -", "= −"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    _save(fig, out_png)


def var_boundary(asset_returns: pd.DataFrame, out_png: Path, engine: GarchVarEngine, ticker: str = "AIRPORT.KL",
                 names: dict[str, str] | None = None) -> None:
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
    dist = DIST_LABEL.get(str(selected["dist"]), str(selected["dist"]))
    name = (names or {}).get(t)
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.plot(x.index, x, label="Daily log return", lw=0.6, color=GREY, alpha=0.75)
    ax.plot(x.index, mu_in + q05 * sigma_in, label=f"In-sample 95% bound ({dist})", lw=0.9, color=SKY)
    ax.plot(v95.index, -v95, label="Out-of-sample 95% VaR", lw=1.1, color=BLUE)
    ax.plot(v99.index, -v99, label="Out-of-sample 99% VaR", lw=1.1, color=CORAL, ls="--")
    aligned = x.loc[oos_idx]
    br = aligned[aligned < -v95.reindex(aligned.index)]
    ax.scatter(br.index, br.values, color=GOLD, s=14, zorder=5, edgecolor="white", lw=0.4, label=f"95% VaR breaches (n={len(br)})")
    ax.axhline(0, color=INK, lw=0.6)
    _mark_events(ax)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Daily log return")
    _title(ax, f"{name} ({t}): returns versus GARCH(1,1) VaR" if name else f"{t}: returns versus GARCH(1,1) VaR",
           f"Expanding-window out-of-sample forecasts, refit every {engine.config.oos_refit_frequency} days after a "
           f"{engine.config.oos_burn_in}-day burn-in")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)
    _save(fig, out_png)


def var_coverage(table_b: pd.DataFrame, out_png: Path) -> None:
    """图 7-2：多水平 VaR 实际与名义突破率 / Figure 7-2: observed vs nominal exceedance rates."""
    data = table_b.dropna(subset=["OOS_T", "Failures"])
    levels = sorted(data["VaR_Level"].dropna().unique())
    if not levels:
        return
    expected = [1.0 - lv for lv in levels]
    observed = [data[data["VaR_Level"] == lv]["Failures"].sum() / data[data["VaR_Level"] == lv]["OOS_T"].sum() for lv in levels]
    x, w = np.arange(len(levels)), 0.36
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.grid(axis="x", visible=False)
    b1 = ax.bar(x - w / 2, expected, w, color="#c9ced8", label="Nominal tail probability")
    b2 = ax.bar(x + w / 2, observed, w, color=CORAL, label="Observed exceedance rate (pooled)")
    for bars, color in ((b1, MUTED), (b2, CORAL)):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2%}", ha="center", va="bottom",
                    fontsize=8.5, color=color, fontweight="bold")
    ax.set_xticks(x, [f"{lv:.1%}".replace(".0%", "%") + " VaR" for lv in levels])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of out-of-sample days")
    ax.set_ylim(0, max(max(expected), max(observed)) * 1.15)
    _title(ax, "Multilevel VaR coverage", "Pooled out-of-sample exceedance rate across firms vs. the nominal tail probability")
    ax.legend(loc="upper right")
    _save(fig, out_png)


def _power_label(target: str, estimator: str, duplicated: bool) -> str:
    base = POWER_LABEL.get(target, target.replace("_", " "))
    if duplicated:
        est = ESTIMATOR_LABEL.get(estimator, estimator.replace("_", " "))
        return f"{base} · {est}"
    return base


def power_forest(power: pd.DataFrame, out_png: Path) -> None:
    """图 8-1：MDE 与合理效应量之比（对数轴），按功效判定着色。
    Figure 8-1: ratio of the MDE to a plausible effect (log axis), coloured by power verdict.
    """
    data = power.dropna(subset=["MDE_80pct", "plausible"]).reset_index(drop=True)
    data = data[data["plausible"] > 0]
    if data.empty:
        return
    ratio = (data["MDE_80pct"] / data["plausible"]).to_numpy()
    dup = data["target"].duplicated(keep=False)
    labels = [_power_label(str(t), str(e), bool(d)) for t, e, d in zip(data["target"], data["estimator"], dup)]
    y = np.arange(len(data))[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.42 * len(data) + 1.8)))
    lo, hi = min(ratio.min(), 1.0) / 1.6, max(ratio.max(), 1.0) * 1.6
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.axvspan(1.0, hi, color="#fdf0f0", zorder=0, lw=0)
    ax.axvline(1.0, color=INK, lw=1.0)
    ax.text(1.0, 1.0, " MDE = plausible effect", transform=ax.get_xaxis_transform(), va="bottom", ha="left", fontsize=8.5, color=INK)
    for yi, r, v in zip(y, ratio, data["verdict"]):
        color = VERDICT_STYLE.get(str(v), (GREY, str(v)))[0]
        ax.plot([1.0, r], [yi, yi], color=color, lw=1.6, alpha=0.6, zorder=2)
        ax.scatter([r], [yi], color=color, s=60, zorder=3, edgecolor="white", lw=0.8)
        ax.text(r * (1.07 if r >= 1 else 1 / 1.07), yi, f"×{r:.2f}", va="center", ha="left" if r >= 1 else "right", fontsize=8, color=color)
    ax.set_yticks(y, labels, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}×"))
    ax.set_xlabel("MDE at 80% power ÷ plausible effect (log scale)")
    present = [k for k in VERDICT_STYLE if k in set(data["verdict"])]
    ax.legend(handles=[Patch(facecolor=VERDICT_STYLE[k][0], label=VERDICT_STYLE[k][1]) for k in present],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(present))
    _title(ax, "How large an effect could each test detect?",
           "Values above 1× mean a realistic effect would likely be missed")
    _save(fig, out_png)


def dcc_path(residuals: pd.DataFrame, out_png: Path, event_date: str, pair: tuple[str, str] | None = None, alignment_for=None,
             pairs: list[tuple[str, str]] | None = None, names: dict[str, str] | None = None) -> None:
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
    names = names or {}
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
        rho = pd.Series(np.asarray(rho, dtype=float), index=aligned.index)
        mode = rule(p[0], p[1])
        mode_text = "contemporaneous returns" if mode == "contemporaneous" else "two-day overlapping returns"
        a, b = names.get(p[0], p[0]), names.get(p[1], p[1])
        fig, ax = plt.subplots(figsize=(11, 5.2))
        ax.plot(rho.index, rho, color=SKY, lw=0.8, label="Daily DCC correlation")
        ax.plot(rho.index, rho.rolling(21, min_periods=5).mean(), color=NAVY, lw=1.9, label="21-day average")
        _mark_events(ax, event_date)
        ax.set_ylabel("Conditional correlation")
        _title(ax, f"Conditional correlation: {a} – {b}",
               f"Pairwise DCC-GARCH(1,1) on GARCH standardized residuals ({p[0]} – {p[1]}, {mode_text})")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
        _save(fig, out_png)
        return
