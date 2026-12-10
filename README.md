<div align="center">

# MH370 黑天鹅 · MH370 as a Black Swan

**一次航空灾难如何冲击全球资本市场**<br/>
**How an aviation disaster hit global capital markets**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-55%20passed-2ea44f)
![Tables](https://img.shields.io/badge/results-35%20tables%20%C2%B7%206%20figures-informational)

### [📖 中文说明](README_cn.md) &nbsp;·&nbsp; [📖 English](README_en.md)

</div>

![Event-time CAAR](results/figures/figure4_1_event_time_caar.png)

| | 中文 | English |
|---|---|---|
| 价格 · Prices | 平均 CAR −2.37%，校正截面相关后不显著（p=0.203） | Mean CAR −2.37%, not significant after correcting for cross-sectional correlation (p=0.203) |
| 传染 · Contagion | 无：Forbes-Rigobon 0/38，DCC 0/57 | None: Forbes-Rigobon 0/38, DCC 0/57 |
| 波动 · Volatility | 无 MH370 特有放大：DiD −0.091（p=0.343） | No MH370-specific amplification: DiD −0.091 (p=0.343) |
| 尾部 · Tails | GARCH-VaR 对 21/75 家公司覆盖不足 | GARCH-VaR under-covers the tails for 21/75 firms |
| 功效 · Power | 多数检验功效不足（N_eff≈28） | Most tests are underpowered (N_eff≈28) |

```bash
pip install -r requirements.txt && python -m mh370_study.run_all
```

方法与模型 · Methods: [中文](METHODS_cn.md) / [English](METHODS_en.md) &nbsp;|&nbsp; 一致性核验 · Consistency audit: [中文](CONSISTENCY_AUDIT_cn.md) / [English](CONSISTENCY_AUDIT_en.md)
