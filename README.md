<p align="center">
  <img src="assets/banner_en.svg" alt="MH370 as a Black Swan: how an aviation disaster hit global capital markets" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13"/>
  <img src="https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white" alt="pandas"/>
  <img src="https://img.shields.io/badge/statsmodels-0.15-4B8BBE" alt="statsmodels"/>
  <img src="https://img.shields.io/badge/arch-8.0-6f42c1" alt="arch"/>
  <a href="https://github.com/shuaixia117/BlackSwanMH370/actions/workflows/tests.yml"><img src="https://github.com/shuaixia117/BlackSwanMH370/actions/workflows/tests.yml/badge.svg" alt="tests"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"/></a>
  <img src="https://img.shields.io/badge/reproducible-one%20command-ff6b6b" alt="reproducible with one command"/>
</p>

<p align="center">
  <b>English</b> · <a href="README_cn.md">中文</a> · <a href="docs/METHODS_en.md">Methods and models</a> · <a href="results/results_index_en.csv">Results index</a>
</p>

> [!IMPORTANT]
> **In one sentence:** markets treated MH370 as a **local, moderate shock**. Share prices fell by about 2.4% on average, but this cannot be told apart from cross-sectionally correlated noise. There was **no contagion** between assets and **no MH370-specific volatility amplification**. A single calendar event yields few effectively independent observations (N_eff≈28), so null results for small and medium effects mean "underpowered", not "no effect".

<details>
<summary><b>Contents</b></summary>

1. [Why MH370](#why-mh370)
2. [Findings at a glance](#findings-at-a-glance)
3. [Sample](#sample)
4. [Research design](#research-design)
5. [Results](#results)
6. [Robustness checks](#robustness-checks)
7. [Limitations](#limitations)
8. [Quick start](#quick-start)
9. [Project structure](#project-structure)
10. [Data sources and acknowledgements](#data-sources-and-acknowledgements)
11. [Citation](#citation) · [License](#license)

</details>

## Why MH370

Malaysia Airlines flight MH370 disappeared on **8 March 2014** with 239 people on board. Unlike most corporate events, it was sudden, unexplained and global: the airline was Malaysian, most passengers were Chinese, and the search drew in governments and firms across Asia, Europe and North America. That makes it a clean natural experiment for a question that matters to investors and risk managers:

**Does a "black swan" aviation disaster reprice the firms exposed to it, spread across markets, and break standard risk models?**

The study takes **10 March 2014**, the first trading day after the disappearance, as the event date and follows 75 listed firms through 2012–2016.

```mermaid
gantt
    title Study timeline (dates on the Hong Kong trading calendar)
    dateFormat YYYY-MM-DD
    axisFormat %Y-%m
    section Windows
    Estimation window [−210, −30]       :done, est, 2013-05-03, 2014-01-23
    Event window [−5, +30]              :active, ev, 2014-03-03, 2014-04-23
    Confirmatory volatility [+1, +60]   :crit, vol, 2014-03-11, 2014-06-09
    Reference only [+61, +120]          :ref, 2014-06-10, 2014-09-02
    section Events
    MH370 disappears (8 Mar)            :milestone, m1, 2014-03-08, 0d
    MH17 shot down (17 Jul, confounder) :milestone, m2, 2014-07-17, 0d
```

## Findings at a glance

| | Question | Answer | Key evidence |
|:-:|---|---|---|
| 📉 | Were share prices significantly repriced? | **Negative, not significant** once cross-sectional correlation is corrected for | CAR[−5,+30] = **−2.37%**, ADJ-BMP p = 0.203 |
| 🌐 | Was there contagion? | **No**, ordinary interdependence | Forbes-Rigobon **0/38**, DCC **0/57** (after FDR) |
| 🌪️ | Did idiosyncratic volatility rise? | **No** MH370-specific amplification | 60-day DiD = **−0.091**, permutation p = 0.343 |
| 🎯 | Does GARCH-VaR cover the tails? | **Not for some firms** | Kratz multilevel test rejects for **21/75** |
| 🔋 | Is there enough statistical power? | **Mostly not** | CAR MDE of **4.7%** exceeds a plausible 3% effect |

## Sample

<table>
<tr>
<td width="45%" valign="top">

```mermaid
%%{init: {'theme':'base','themeVariables':{'pie1':'#0d2a4d','pie2':'#3b6fb6','pie3':'#7fb3ff','pie4':'#ff6b6b','pieSectionTextColor':'#ffffff','pieStrokeColor':'#ffffff','pieOuterStrokeWidth':'0px','pieOpacity':'1'}}}%%
pie showData title Firms by industry channel
    "Airlines" : 30
    "Hotels & tourism" : 16
    "Insurance & finance" : 16
    "Airports" : 13
```

</td>
<td width="55%" valign="top">

| | |
|---|---|
| **Firms** | 75 |
| **Countries and territories** | 23 |
| **Currencies** | 16 |
| **Local benchmarks** | 17 |
| **Size** | 51 large · 24 small and mid |
| **Period** | 2012-01-03 → 2016-12-30 |
| **Prices** | Yahoo Finance adjusted close |

</td>
</tr>
</table>

Firms are graded by how directly MH370 could touch them:

| Exposure tier | Firms | Examples |
|---|:-:|---|
| Direct (Malaysia and China) | 4 | Air China, China Eastern, China Southern, AirAsia |
| Asia-Pacific airlines | 9 | Singapore Airlines, ANA, Japan Airlines, Korean Air, Thai Airways |
| Regional airlines | 6 | JetBlue, Alaska Air, SkyWest, Copa, Norwegian Air Shuttle |
| Global airlines | 11 | Delta, United, American, Lufthansa, Air France-KLM |
| Airports | 13 | Shanghai Airport, Beijing Capital Airport, Malaysia Airports, Fraport, Groupe ADP |
| Insurance and finance | 16 | Ping An, China Pacific Insurance, PICC, Maybank, Munich Re |
| Hotels and tourism | 16 | Trip.com, Expedia, Booking, Marriott, IHG, Shangri-La |

The 13 firms in the first two tiers form the **treated group** in the volatility DiD; the other 62 are the control group.

**Factor data:** French regional FF3/FF5 factors (North America, Europe, Japan, Asia Pacific) and JKP country factors (China, Malaysia, Korea, Turkey, Thailand), plus daily USD exchange rates for every local currency. The repository holds cleaned, analysis-ready files only.

## Research design

```mermaid
flowchart LR
    A[("Prices · benchmarks<br/>factors · FX")]:::data --> B["Ch.3<br/>Alignment and<br/>descriptives"]
    B --> C["Ch.4<br/>Event study"]:::core
    B --> D["Ch.5<br/>DCC and Forbes-Rigobon<br/>contagion"]:::core
    B --> E["Ch.6<br/>Volatility<br/>AVR and DiD"]:::core
    B --> F["Ch.7<br/>GARCH-VaR<br/>backtests"]:::core
    C & D & E & F --> G["Ch.8<br/>Power and MDE"]
    G --> H(["Ch.9<br/>Headline results"]):::out
    classDef data fill:#0d2a4d,color:#fff,stroke:#7fb3ff
    classDef core fill:#e8f1ff,stroke:#3b6fb6,color:#0d2a4d
    classDef out fill:#ff6b6b,color:#fff,stroke:#c94747
```

| Chapter | Question | Methods |
|---|---|---|
| **3** Data | Are returns well behaved? | Local trading calendars, descriptive statistics, ARCH-LM |
| **4** Prices | Was there repricing? | Market-model event study, 8 windows; Corrado, bootstrap, calendar placebo + BH-FDR; Plain-CS / Patell / BMP / **ADJ-BMP**; HC3 exposure-gradient regression; FF3/FF5 USD excess-return models |
| **5** Contagion | Did correlations jump? | Pairwise DCC-GARCH(1,1) on 19 core pairs; Forbes-Rigobon heteroskedasticity-adjusted test |
| **6** Volatility | Did risk stay elevated? | Idiosyncratic volatility ratio (AVR); treated-vs-control DiD with 9,999 permutations; size interaction |
| **7** Tail risk | Do VaR models hold up? | GARCH(1,1) with normal / t / skewed t chosen by penalized BIC; expanding-window out-of-sample VaR at 95–99.5%; Kupiec, Christoffersen, Kratz multilevel tests |
| **8** Power | Could we have detected it? | Minimum detectable effect (MDE) at 80% power vs. plausible effects from the literature |

<details>
<summary><b>Key design choices</b></summary>

- **Confounding event.** MH17, the same airline's second disaster, falls about 87–90 trading days after the event. It is excluded from every placebo draw, and confirmatory windows end by +60 days. Windows reaching +120 days span MH17 and are reported for reference only.
- **Cross-sectional correlation.** All firms share one event date, so their abnormal returns are correlated. ADJ-BMP (Kolari-Pynnönen correction) is the primary aggregate test, and MDEs are computed on the same basis.
- **Closing-time gaps.** Pairs listed in the same region use contemporaneous returns; cross-region pairs use two-day overlapping returns.
- **Regions by listing market.** Benchmarks, factor regions and pair alignment all follow the listing exchange (ADRs → Americas; Hong Kong-listed H shares → Asia Pacific factors). Firms listed in emerging markets use JKP country factors rather than developed-market proxies.
- **Power verdicts.** Significant effects are reported as such. Otherwise the MDE is compared with a plausible effect to separate an *informative null* from *underpowered*.
- **Reproducibility.** One random seed (3702014) with independent streams per test; dependency versions pinned in `requirements.txt`.

Full formulas and parameters: [METHODS_en.md](docs/METHODS_en.md).

</details>

## Results

<p align="center">
  <img src="results/figures/figure4_1_event_time_caar.png" alt="Event-time CAAR" width="92%"/>
</p>

**Fig. 4-1.** The all-firm cumulative average abnormal return (dark navy) drifts down after the event. The shaded band is a 95% interval that ignores cross-sectional correlation and excludes zero at times; once that correlation is corrected for, the decline is no longer significant. High-exposure airlines (red) did *not* fall more than the other firms (blue). The grey area beyond +60 days, which contains MH17, is for reference only.

### Price reaction by window

| Window | τ (trading days) | Mean CAR | ADJ-BMP p | Status |
|---|:-:|--:|:-:|---|
| short | [−1, +1] | −0.36% | 0.590 | confirmatory |
| sym3 | [−3, +3] | +0.36% | 0.495 | confirmatory |
| sym5 | [−5, +5] | +0.11% | 0.761 | confirmatory |
| med | [−5, +10] | −0.67% | 0.646 | confirmatory |
| **long** | **[−5, +30]** | **−2.37%** | **0.203** | **confirmatory (headline)** |
| post20 | [+1, +20] | −0.14% | 0.984 | confirmatory |
| post60 | [+1, +60] | −1.58% | 0.624 | confirmatory |
| post120 | [+1, +120] | −5.94% | 0.156 | spans MH17, reference only |

No window is significant after the correction. Without it, the long window would look significant (Plain-CS p = 0.023), which shows why the correction matters for a single-date event.

### Contagion, tail risk and power

| Fig. 5-1 Core-pair DCC path | Fig. 7-2 Multilevel VaR coverage |
|:-:|:-:|
| <img src="results/figures/figure5_1_core_pair_dcc_path.png" alt="Core-pair DCC"/> | <img src="results/figures/figure7_2_multilevel_var_coverage.png" alt="Multilevel VaR coverage"/> |
| China Eastern–Air China correlation shows no structural jump around MH370 | Exceedance rates sit above nominal at every level: 5.6% · 3.0% · 1.34% · 0.76% |

<p align="center">
  <img src="results/figures/figure8_1_power_mde_forest.png" alt="Power forest plot" width="80%"/>
</p>

**Fig. 8-1.** Each dot is a test's minimum detectable effect at 80% power divided by a plausible effect size. Dots to the right of 1× (the shaded side) mean the test would likely miss a realistic effect; colours give the power verdict.

<details>
<summary><b>More figures: data coverage and VaR boundaries</b></summary>

| Fig. 3-1 Data coverage | Fig. 7-1 GARCH VaR boundaries |
|:-:|:-:|
| <img src="results/figures/figure3_1_data_coverage_heatmap.png" alt="Data coverage heatmap"/> | <img src="results/figures/figure7_1_garch_var_boundary.png" alt="GARCH VaR boundary"/> |
| Firm × trading-day availability by listing-market region, with MH370 and MH17 marked | Realized returns of Malaysia Airports against out-of-sample 95% and 99% VaR |

</details>

<details>
<summary><b>Ch.3 Data properties</b></summary>

Daily returns are heavy-tailed, with a median kurtosis of 7.3. For 58 of the 75 firms, a 5-lag ARCH-LM test rejects the null of no ARCH effects, which supports GARCH-type models later on.

</details>

<details>
<summary><b>Ch.4 Price shock</b></summary>

- Long window [−5,+30]: mean CAR **−2.37%**. Significant without a correction for cross-sectional correlation (Plain-CS p=0.023, BMP p=0.038), not significant with it (**ADJ-BMP p=0.203**).
- Short windows ([−1,+1] to [−5,+5]) show no detectable reaction.
- 120 days post-event: CAR −5.94% (ADJ-BMP p=0.156); this window spans MH17 and is for reference only.
- After FDR correction, firm-level rejections are 0 in every window.
- Exposure-gradient slope 0.007 (p=0.73); size contrasts and channel effects are not significant.
- Alternative estimation windows give CARs of −3.0% and −2.7% over the extended window [−5,+40], in the same direction.
- FF3/FF5 USD excess-return models give long-window CAARs of −2.55% and −1.79% (ADJ-BMP p=0.24 and 0.38) with 0 FDR rejections, so the conclusion does not depend on the normal-return model.

</details>

<details>
<summary><b>Ch.5 Contagion</b></summary>

- MH17-free windows (w40, w60): Forbes-Rigobon rejects **0/38**. Heteroskedasticity-adjusted correlation changes are negative (w40 −0.168, w60 −0.062): interdependence, not contagion.
- DCC: mean conditional-correlation changes of −0.008 to −0.016 across three windows, **0/57** FDR rejections; still 0 with pre-event correlation targeting.
- Only the 90-day window spanning MH17 rejects one pair, AirAsia–Munich Re (FDR p=0.029). This reflects the Malaysia Airlines disaster cluster, not MH370 alone.

</details>

<details>
<summary><b>Ch.6 Volatility</b></summary>

- 60-day confirmatory window: mean logAVR **−0.154** (t≈−4.2); only 28% of firms have AVR > 1. Shorter pre-windows shrink the decline to between −0.06 and −0.14, so it reflects a high-volatility baseline in late 2013, not an event effect. The 120-day reference window agrees (−0.156, 25%).
- Treated (13 high-exposure airlines) vs. control DiD: **−0.091** (permutation p=0.343); market-relative DiD 0.035 (p=0.732). At 120 days: −0.038 (p=0.665) and 0.130 (p=0.175).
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

- Aggregate CAR MDE: 4.7% (long window) and 11.5% (120 days), both above a plausible 3% effect.
- Exposure-gradient and size-moderation MDEs are 3 to 7 times the plausible effect.
- Volatility DiD MDE (60 days): 0.27, 2.7 times the plausible 0.10.
- DCC correlation shifts: cross-region pair MDE 0.054, an informative null; intra-region pair MDE 0.100, borderline, judged underpowered.
- The Kupiec test at 99% VaR has only 0.33 power to detect a true exceedance rate of 1.5%.

</details>

## Robustness checks

| Check | What it rules out | Outcome |
|---|---|---|
| Calendar placebo (999 pseudo-events, MH17 excluded) | Results driven by ordinary market drift | Firm-level FDR rejections 0 |
| Corrado rank test and bootstrap | Non-normal abnormal returns | Same conclusions |
| Alternative estimation windows | Sensitivity to the estimation period | Same sign, similar size |
| FF3/FF5 USD excess-return models | Dependence on the market model | −2.55% / −1.79%, not significant |
| Pre-event correlation targeting (DCC) | Correlation level set by post-event data | Still 0 FDR rejections |
| Shorter AVR pre-windows | High-volatility baseline in 2013 | Volatility decline shrinks |
| Market-relative DiD | Market-wide volatility moves | Not significant |

## Limitations

- **One event, one date.** All firms share the same event day, so the effective sample is about 28 independent observations; small effects cannot be ruled out.
- **MH17 caps the horizon.** The second disaster four months later limits clean inference to +60 trading days.
- **Global trading hours.** Overlapping returns soften but do not remove closing-time gaps between regions.
- **Free price data.** Adjusted closes from Yahoo Finance; thinly traded days appear as missing observations (Fig. 3-1).

## Quick start

```bash
git clone https://github.com/shuaixia117/BlackSwanMH370.git
```

```bash
cd BlackSwanMH370 && pip install -r requirements.txt
```

```bash
python -m mh370_study.run_all
```

```bash
python -m pytest -q
```

A full run takes about 4–7 minutes and writes **35 tables** to `results/tables/` and **6 figures** to `results/figures/`; the environment and run time go to `results/logs/run_manifest.json`. Add `--run-all-pair-screening` for an exploratory DCC/FR screen of all asset pairs (slow).

| Start with | File |
|---|---|
| Headline results | [`table9_1_headline_results.csv`](results/tables/table9_1_headline_results.csv) |
| Aggregate CAR tests | [`table4_1_aggregate_caar_tests.csv`](results/tables/table4_1_aggregate_caar_tests.csv) |
| Contagion tests | [`table5_1_forbes_rigobon.csv`](results/tables/table5_1_forbes_rigobon.csv) · [`table5_2_dcc_core_pairs.csv`](results/tables/table5_2_dcc_core_pairs.csv) |
| Volatility DiD | [`table6_2_volatility_did.csv`](results/tables/table6_2_volatility_did.csv) |
| VaR backtests | [`table7_2_var_backtests.csv`](results/tables/table7_2_var_backtests.csv) · [`table7_3_multilevel_var.csv`](results/tables/table7_3_multilevel_var.csv) |
| Power and MDE | [`table8_1_power_mde.csv`](results/tables/table8_1_power_mde.csv) |
| Every table, described | [`results_index_en.csv`](results/results_index_en.csv) |

## Project structure

<details>
<summary><b>Directory tree</b></summary>

```
BlackSwanMH370/
├── README.md                     project description (English, homepage)
├── README_cn.md                  project description (Chinese)
├── requirements.txt
├── LICENSE                       MIT license (code and documentation)
├── CITATION.cff                  citation metadata
├── .github/workflows/tests.yml   CI: runs the unit tests on every push
├── assets/                       README banners and social preview image
├── docs/
│   ├── METHODS_en.md / _cn.md    methods and models
│   └── file_inventory_en.csv / _cn.csv  inventory of all files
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
│   ├── metadata/                 sample list, benchmark pairings, benchmark list
│   ├── prices/companies/         daily prices of 75 firms
│   ├── prices/benchmarks/        17 benchmark indices
│   ├── factors/french/           French regional FF3/FF5 factors
│   ├── factors/jkp/              JKP country FF3/FF5 factors
│   └── fx/                       exchange rates
├── results/
│   ├── results_index_en.csv / _cn.csv  index of result tables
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
- **Factor files:** `<region>_<FF3|FF5>_daily_decimal.csv`; JKP files are `JKP_<country>_<FF3|FF5>_daily_decimal.csv`, e.g. `JKP_mys_FF3_daily_decimal.csv`.
- **Result tables:** start with the thesis table number or chapter, e.g. `table4_1_…`, `ch5_…`, `appendix_…`.
- **Documentation:** lives in `docs/`; Chinese versions end in `_cn` and English versions in `_en` (the READMEs stay at the root, and the English one is `README.md`).

</details>

## Data sources and acknowledgements

| Data | Source | Used for |
|---|---|---|
| Daily prices of 75 firms and 17 benchmark indices | Yahoo Finance (adjusted close) | Returns, market model, GARCH |
| Regional FF3/FF5 factors | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | Factor models for North America, Europe, Japan and Asia Pacific listings |
| Country factors | [JKP Global Factor Data](https://jkpfactors.com/) (Jensen, Kelly & Pedersen, 2023) | Factor models for China, Malaysia, Korea, Turkey and Thailand listings |
| Exchange rates | Yahoo Finance: daily USD rates in `data/fx/` (not recorded separately in the repository) | USD conversion for the factor models |

Thanks to Kenneth R. French and to Theis Jensen, Bryan Kelly and Lasse Pedersen for making their factor data freely available. Third-party data remain subject to their providers' terms of use. Methodological references are listed in [docs/METHODS_en.md](docs/METHODS_en.md#9-references).

## Citation

GitHub shows a **Cite this repository** button generated from [`CITATION.cff`](CITATION.cff). In BibTeX:

```bibtex
@software{blackswanmh370,
  author = {shuaixia117},
  title  = {MH370 as a Black Swan: How an Aviation Disaster Hit Global Capital Markets},
  year   = {2026},
  url    = {https://github.com/shuaixia117/BlackSwanMH370}
}
```

## License

Code and documentation are released under the [MIT License](LICENSE). The data in `data/` are not covered by it (see above).
