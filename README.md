<div align="center">

# MH370 as a Black Swan: How an Aviation Disaster Hit Global Capital Markets

**75 listed firms · 23 countries and territories · 6 econometric frameworks · every result reproducible with one command**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-55%20passed-2ea44f)
![Tables](https://img.shields.io/badge/results-35%20tables%20%C2%B7%206%20figures-informational)
![Seed](https://img.shields.io/badge/seed-3702014-lightgrey)

[中文](README_cn.md) · [Methods and models](METHODS_en.md) · [Consistency audit](CONSISTENCY_AUDIT_en.md)

</div>

![Event-time cumulative average abnormal return](results/figures/figure4_1_event_time_caar.png)

> **In one sentence:** markets treated MH370 as a local, moderate shock. Share prices fell by about 2.4% on average, but this cannot be told apart from cross-sectionally correlated noise; there was no contagion between assets and no MH370-specific volatility amplification. A single calendar event yields few effectively independent observations (N_eff≈28), so null results for small and medium effects mean "underpowered", not "no effect".

## Findings at a glance

Malaysia Airlines flight MH370 disappeared on 8 March 2014. Taking 10 March 2014, the first trading day afterwards, as the event date, the project answers five questions:

| Question | Answer | Key evidence |
|---|---|---|
| Were share prices significantly repriced? | Negative, but not significant after correcting for cross-sectional correlation | CAR[−5,+30] = **−2.37%**, ADJ-BMP p = 0.203 |
| Was there contagion? | No; ordinary interdependence | Forbes-Rigobon **0/38**, DCC **0/57** (after FDR) |
| Did idiosyncratic volatility rise? | No | 60-day DiD = **−0.091**, permutation p = 0.343 |
| Does GARCH-VaR cover the tails? | Not for some firms | Kratz multilevel test rejects for **21/75** |
| Is there enough statistical power? | Most tests are underpowered | CAR MDE of **4.7%** exceeds a plausible 3% effect |

## Research design

```mermaid
flowchart LR
    A["Prices, benchmarks, factors, FX<br/>2012–2016"] --> B["Ch.3<br/>Alignment and description"]
    B --> C["Ch.4<br/>Event study"]
    B --> D["Ch.5<br/>DCC and FR contagion"]
    B --> E["Ch.6<br/>Volatility AVR and DiD"]
    B --> F["Ch.7<br/>GARCH-VaR backtests"]
    C & D & E & F --> G["Ch.8<br/>Power and MDE"]
    G --> H["Ch.9<br/>Summary"]
```

- **Confounding event:** the MH17 crash on 17 July 2014 was the same airline's second disaster, about 87–90 trading days after the event. It is excluded from every placebo draw, and confirmatory windows end by +60 days; 120-day windows span MH17 and are reported for reference only.
- **Cross-sectional correlation:** abnormal returns of firms sharing one calendar event are correlated, so ADJ-BMP (Kolari-Pynnönen correction) is the primary test, and MDEs are computed on the same basis.
- **Closing-time gaps:** asset pairs listed in the same region use contemporaneous returns; cross-region pairs use two-day overlapping returns.
- **Robustness:** calendar placebo (pseudo-event windows overlap neither the true window nor MH17±5 days), alternative estimation windows, and FF3/FF5 USD excess-return factor models (factor regions follow the listing exchange; firms listed in emerging markets use JKP country factors).
- **Power verdicts:** first ask whether the observed effect is significant; if not, compare the MDE with a plausible effect to separate an "informative null" from "underpowered".
- **Reproducibility:** one random seed (3702014) with independent random streams per test; dependency versions pinned in `requirements.txt`.

## Data

| Category | Contents |
|---|---|
| Sample firms | 75 firms, 23 countries and territories, 16 currencies |
| Industry channel | Airlines 30 · Hotels and tourism 16 · Insurance and finance 16 · Airports 13 |
| Exposure gradient | Direct 4 · Asia-Pacific airlines 9 · Regional airlines 6 · Global airlines 11 |
| Size | Large 51 · Small and mid 24 |
| Market benchmarks | 17 local indices; each firm is paired with the index of its listing market |
| Factors | French regional FF3/FF5 factors (North America, Europe, Japan, Asia Pacific); JKP country factors (China, Malaysia, Korea, Turkey, Thailand) |
| FX | Daily USD exchange rates for each local currency |
| Price source | Yahoo Finance adjusted close, 2012-01-03 to 2016-12-30 |

The repository contains only cleaned, analysis-ready files, not the raw downloads. The French Developed files and the JKP single-factor files are for reference only and are not used by the code.

## Main results

The lead figure is **Fig. 4-1**: the all-firm cumulative average abnormal return (black) drifts down after the event. The grey band is a 95% interval that ignores cross-sectional correlation and excludes zero at times; once that correlation is corrected for, the long-window decline is no longer significant. High-exposure airlines (red) did not fall more than the lower-exposure group (blue).

| Fig. 5-1 Core-pair DCC path | Fig. 7-2 Multilevel VaR coverage |
|---|---|
| ![Core-pair DCC](results/figures/figure5_1_core_pair_dcc_path.png) | ![Multilevel VaR coverage](results/figures/figure7_2_multilevel_var_coverage.png) |
| China Eastern–Air China correlation shows no structural jump around MH370 | VaR exceedance rates are above nominal at all four levels |

![Power forest plot](results/figures/figure8_1_power_mde_forest.png)

**Fig. 8-1** A red dot (MDE at 80% power) to the right of the blue square (plausible effect) means the test is underpowered.

<details>
<summary><b>Ch.3 Data properties</b></summary>

Daily returns are heavy-tailed, with a median kurtosis of 7.3. For 58 of the 75 firms, a 5-lag ARCH-LM test rejects the null of no ARCH effects, which supports GARCH-type models later on.

</details>

<details>
<summary><b>Ch.4 Price shock</b></summary>

- The mean CAR over the long window [−5,+30] is **−2.37%**: significant without a correction for cross-sectional correlation (Plain-CS p=0.023, BMP p=0.038), not significant with it (**ADJ-BMP p=0.203**).
- Short windows ([−1,+1] to [−5,+5]) show no detectable reaction.
- The 120-day post-event CAR is −5.94% (ADJ-BMP p=0.156); that window spans MH17 and is for reference only.
- After FDR correction, firm-level rejections are 0 in every window.
- The exposure-gradient slope is 0.007 (p=0.73); size contrasts and channel effects are not significant.
- With alternative estimation windows, the CAR over the extended window [−5,+40] is −3.0% and −2.7%, in the same direction (a longer window, not directly comparable with −2.37%).
- Under FF3/FF5 USD excess-return models, the long-window CAAR is −2.55% and −1.79% (ADJ-BMP p=0.24 and 0.38), with 0 FDR rejections, so the conclusion does not depend on the normal-return model.

</details>

<details>
<summary><b>Ch.5 Contagion</b></summary>

- In the MH17-free windows (w40, w60), the Forbes-Rigobon test rejects **0/38**; heteroskedasticity-adjusted correlation changes are negative (w40 −0.168, w60 −0.062), which is interdependence, not contagion.
- Mean conditional-correlation changes in the three DCC windows range from −0.008 to −0.016, with **0/57** FDR rejections; still 0 with pre-event correlation targeting.
- Only in the 90-day window spanning MH17 is AirAsia–Munich Re (5099.KL–MUV2.DE) rejected (FDR p=0.029). This reflects the Malaysia Airlines disaster cluster, not MH370 alone.

</details>

<details>
<summary><b>Ch.6 Volatility</b></summary>

- Over the 60-day confirmatory window, mean logAVR is **−0.154** (t≈−4.2) and only 28% of firms have AVR > 1. Shorter pre-windows shrink the decline to between −0.06 and −0.14, so it reflects a high-volatility baseline in late 2013 rather than an event effect. The 120-day reference window gives the same picture (−0.156, 25%).
- The DiD of the treated group (13 high-exposure airlines) against the control group is **−0.091** (permutation p=0.343); the market-relative DiD is 0.035 (p=0.732). In the 120-day reference window they are −0.038 (p=0.665) and 0.130 (p=0.175).
- Size contrasts and interaction terms are not significant.

</details>

<details>
<summary><b>Ch.7 Tail risk</b></summary>

- Distribution choice: Student-t 62 firms, normal 8, skewed t 5; median α+β 0.946; 4 firms at the persistence boundary.
- Pooled out-of-sample VaR exceedance rates: 5.6% at 95%, 3.0% at 97.5%, 1.34% at 99%, 0.76% at 99.5%, all above nominal.
- The Kratz multilevel test (Nass correction) rejects for **21/75** firms.

</details>

<details>
<summary><b>Ch.8 Statistical power</b></summary>

- The aggregate CAR MDE is 4.7% (long window) and 11.5% (120 days post-event), both above the plausible effect of 3%.
- MDEs for the exposure gradient and size moderation are 3 to 7 times the plausible effect.
- The volatility DiD MDE (60 days) is 0.27, 2.7 times the plausible effect of 0.10.
- DCC correlation shifts: the cross-region pair has an MDE of 0.054, an informative null; the intra-region pair has an MDE of 0.100, borderline, judged underpowered.
- The power of the Kupiec test at 99% VaR to detect a true exceedance rate of 1.5% is only 0.33.

</details>

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python -m mh370_study.run_all
```

```bash
python -m pytest -q
```

A full run takes about 4–7 minutes and writes 35 tables and 6 figures to `results/`; the environment and run time are recorded in `results/logs/run_manifest.json`. Add `--run-all-pair-screening` for an exploratory DCC/FR screen of all asset pairs (slow).

## Methods at a glance

| Chapter | Methods |
|---|---|
| Ch.3 | Returns on local trading calendars, descriptive statistics, ARCH-LM |
| Ch.4 | Market-model event study (estimation window [−210,−30], 8 windows); Corrado, bootstrap, calendar placebo + BH-FDR; Plain-CS / Patell / BMP / ADJ-BMP; HC3 exposure-gradient regression; FF3/FF5 USD excess-return models |
| Ch.5 | Pairwise DCC-GARCH(1,1) on 19 core pairs; Forbes-Rigobon heteroskedasticity-adjusted test |
| Ch.6 | Idiosyncratic volatility amplification ratio (AVR); treated-vs-control DiD with permutation test; size-interaction regression |
| Ch.7 | GARCH(1,1) with normal / t / skewed t chosen by penalized BIC; expanding-window out-of-sample VaR; Kupiec, Christoffersen and Kratz multilevel tests |
| Ch.8 | Minimum detectable effect (MDE) at 80% power, compared with plausible effects from the literature |

Formulas, parameters and test details are in [METHODS_en.md](METHODS_en.md).

<details>
<summary><b>Project structure</b></summary>

```
BlackSwanMH370/
├── README.md                     project description (English, repository homepage)
├── README_cn.md                  project description (Chinese)
├── METHODS_cn.md / METHODS_en.md methods and models
├── CONSISTENCY_AUDIT_cn.md / _en.md  consistency audit report
├── file_inventory_cn.csv / _en.csv   inventory of all files
├── requirements.txt
├── mh370_study/                  analysis code (bilingual comments)
│   ├── config.py                 parameters and paths
│   ├── stats_utils.py            shared statistics
│   ├── data_alignment.py         Ch.3
│   ├── event_study.py            Ch.4, Ch.6
│   ├── factor_models.py          Ch.4 Table 4-4
│   ├── contagion_tests.py        Ch.5
│   ├── garch_var.py              Ch.7
│   ├── robustness.py             Tables 4-3, 5-3
│   ├── power_mde.py              Ch.8
│   ├── headline_summary.py       Ch.9
│   ├── figures.py                figures
│   └── run_all.py                one-command run
├── data/
│   ├── metadata/                 sample list, pairings, benchmarks, factor-region map
│   ├── prices/companies/         daily prices of 75 firms
│   ├── prices/benchmarks/        17 benchmark indices
│   ├── factors/french/           French regional factors
│   ├── factors/jkp/              JKP country factors
│   └── fx/                       exchange rates
├── results/
│   ├── results_index_cn.csv / _en.csv  index of result tables
│   ├── tables/                   35 result tables
│   ├── figures/                  6 figures
│   └── logs/run_manifest.json    environment and run time
└── tests/                        55 unit tests
```

</details>

<details>
<summary><b>Naming conventions</b></summary>

- **Firm price files:** `<ticker>_<company name>.csv`, with "." in the ticker replaced by "_", e.g. `0753_HK_Air_China.csv`.
- **Benchmark files:** `<index code>_<index name>.csv`, e.g. `HSI_Hang_Seng_Index.csv`.
- **Factor files:** `<region>_<FF3|FF5>_daily_decimal.csv`; JKP single-factor files are `JKP_<country>_<theme>_daily_vw_cap.csv`.
- **Result tables:** start with the thesis table number or chapter, e.g. `table4_1_…`, `ch5_…`, `appendix_…`.
- **Documentation:** Chinese versions end in `_cn`, English versions in `_en`.

</details>
