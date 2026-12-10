"""稳健性检验：只重跑替代设定，不修改主估计对象。
Robustness checks: re-run alternative specifications without touching the main estimates.

表 4-3：替代估计窗 + 扩展事件窗；表 5-3：DCC 事件前相关目标。
Table 4-3: alternative estimation windows and an extended event window;
Table 5-3: DCC with pre-event correlation targeting.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .contagion_tests import AlignmentRule, DccConfig, DccFdrEngine
from .event_study import EventStudyConfig, EventStudyEngine


@dataclass(frozen=True)
class RobustnessConfig:
    event_date: str
    random_seed: int = 3702014
    confounding_dates: tuple[str, ...] = ()
    confounding_block: int = 5


class RobustnessEngine:
    def __init__(self, config: RobustnessConfig) -> None:
        self.config = config

    def _common(self) -> dict:
        c = self.config
        return dict(event_date=c.event_date, random_seed=c.random_seed, confounding_dates=c.confounding_dates, confounding_block=c.confounding_block)

    def event_window_sensitivity(self, asset_returns, market_returns, benchmark_map) -> pd.DataFrame:
        """表 4-3：估计窗 [-100,-20] 与 [-150,-10]，检验窗 [-5,+40]。
        Table 4-3: estimation windows [-100,-20] and [-150,-10]; test window [-5,+40].
        """
        specs = [
            ("estimation_window_-100_-20", (-100, -20), (("long_extended", -5, 40),)),
            ("estimation_window_-150_-10", (-150, -10), (("long_extended", -5, 40),)),
        ]
        parts = []
        for name, est, tests in specs:
            out = EventStudyEngine(EventStudyConfig(estimation_window=est, test_windows=tests, **self._common())).run(asset_returns, market_returns, benchmark_map)
            out["Robustness_Test"] = name
            parts.append(out)
        return pd.concat(parts, ignore_index=True)

    def dcc_pre_event_targeting(self, residuals, pairs, alignment_for: AlignmentRule | None = None) -> pd.DataFrame:
        """表 5-3：全样本 vs 仅事件前样本估计 Q̄ / Table 5-3: Q̄ from the full sample vs the pre-event sample only."""
        parts = []
        for targeting in ("full", "pre_event"):
            out = DccFdrEngine(DccConfig(correlation_targeting=targeting, **self._common())).run(residuals, pairs, alignment_for=alignment_for)
            out["Robustness_Test"] = "dcc_pre_event_targeting"
            out["Targeting_Specification"] = targeting
            parts.append(out)
        return pd.concat(parts, ignore_index=True)
