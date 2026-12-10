<p align="center">
  <img src="assets/banner_cn.svg" alt="MH370 黑天鹅：一次航空灾难如何冲击全球资本市场" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13"/>
  <img src="https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white" alt="pandas"/>
  <img src="https://img.shields.io/badge/statsmodels-0.15-4B8BBE" alt="statsmodels"/>
  <img src="https://img.shields.io/badge/arch-8.0-6f42c1" alt="arch"/>
  <a href="https://github.com/shuaixia117/BlackSwanMH370/actions/workflows/tests.yml"><img src="https://github.com/shuaixia117/BlackSwanMH370/actions/workflows/tests.yml/badge.svg" alt="tests"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"/></a>
  <img src="https://img.shields.io/badge/reproducible-one%20command-ff6b6b" alt="一条命令复现"/>
</p>

<p align="center">
  <a href="README.md">English</a> · <b>中文</b> · <a href="docs/METHODS_cn.md">方法与模型</a> · <a href="results/results_index_cn.csv">结果表索引</a>
</p>

> [!IMPORTANT]
> **一句话结论**：市场把 MH370 视为一次**局部、温和的冲击**。股价平均下跌约 2.4%，但与截面相关带来的噪声无法区分；资产之间**没有传染**，也**没有 MH370 特有的波动放大**。单一日历事件的有效独立样本有限（N_eff≈28），因此对中小规模效应的零结果应理解为“功效不足”，而不是“效应不存在”。

<details>
<summary><b>目录</b></summary>

1. [为什么研究 MH370](#为什么研究-mh370)
2. [结论速览](#结论速览)
3. [样本](#样本)
4. [研究设计](#研究设计)
5. [主要结果](#主要结果)
6. [稳健性检验](#稳健性检验)
7. [局限](#局限)
8. [快速开始](#快速开始)
9. [项目结构](#项目结构)
10. [数据来源与致谢](#数据来源与致谢)
11. [引用](#引用) · [许可证](#许可证)

</details>

## 为什么研究 MH370

马来西亚航空 MH370 航班于 **2014 年 3 月 8 日**失联，机上共 239 人。与多数公司事件不同，它突然、原因不明且牵动全球：航空公司在马来西亚，乘客多数来自中国，搜寻工作又把亚洲、欧洲和北美的政府与企业卷入其中。这让它成为检验一个问题的天然实验，这个问题对投资者和风险管理者都很重要：

**一次“黑天鹅”式的航空灾难，会不会让相关公司被重新定价、在市场之间扩散，并让标准风险模型失效？**

研究以 **2014-03-10**（失联后首个交易日）为事件日，跟踪 75 家上市公司在 2012–2016 年的表现。

```mermaid
gantt
    title 研究时间轴（按香港交易日历）
    dateFormat YYYY-MM-DD
    axisFormat %Y-%m
    section 窗口
    估计窗 [−210, −30]          :done, est, 2013-05-03, 2014-01-23
    事件窗 [−5, +30]            :active, ev, 2014-03-03, 2014-04-23
    波动率确认性窗口 [+1, +60]   :crit, vol, 2014-03-11, 2014-06-09
    仅供参考 [+61, +120]         :ref, 2014-06-10, 2014-09-02
    section 事件
    MH370 失联（3 月 8 日）      :milestone, m1, 2014-03-08, 0d
    MH17 被击落（7 月 17 日，混淆事件） :milestone, m2, 2014-07-17, 0d
```

## 结论速览

| | 研究问题 | 回答 | 关键证据 |
|:-:|---|---|---|
| 📉 | 股价是否显著重估？ | **方向为负**，校正截面相关后**不显著** | CAR[−5,+30] = **−2.37%**，ADJ-BMP p = 0.203 |
| 🌐 | 是否发生传染？ | **否**，属于正常相依 | Forbes-Rigobon **0/38**，DCC **0/57**（FDR 后） |
| 🌪️ | 特质波动是否放大？ | **没有** MH370 特有的放大 | 60 日 DiD = **−0.091**，置换 p = 0.343 |
| 🎯 | GARCH-VaR 能否覆盖尾部？ | **部分公司覆盖不足** | Kratz 多水平检验 **21/75** 拒绝 |
| 🔋 | 统计功效是否足够？ | **多数不够** | CAR 的 MDE 为 **4.7%**，高于 3% 的合理效应 |

## 样本

<table>
<tr>
<td width="45%" valign="top">

```mermaid
%%{init: {'theme':'base','themeVariables':{'pie1':'#0d2a4d','pie2':'#3b6fb6','pie3':'#7fb3ff','pie4':'#ff6b6b','pieSectionTextColor':'#ffffff','pieStrokeColor':'#ffffff','pieOuterStrokeWidth':'0px','pieOpacity':'1'}}}%%
pie showData title 按行业渠道划分
    "航空" : 30
    "酒店旅游" : 16
    "保险金融" : 16
    "机场" : 13
```

</td>
<td width="55%" valign="top">

| | |
|---|---|
| **公司** | 75 家 |
| **国家或地区** | 23 个 |
| **货币** | 16 种 |
| **本地基准指数** | 17 个 |
| **规模** | 大型 51 · 中小型 24 |
| **样本期** | 2012-01-03 → 2016-12-30 |
| **价格** | Yahoo Finance 复权收盘价 |

</td>
</tr>
</table>

按 MH370 可能波及的直接程度对公司分级：

| 暴露层级 | 公司数 | 代表公司 |
|---|:-:|---|
| 直接暴露（马来西亚与中国） | 4 | 国航、东航、南航、亚航 |
| 亚太航空 | 9 | 新加坡航空、全日空、日航、大韩航空、泰国航空 |
| 区域航空 | 6 | 捷蓝、阿拉斯加航空、天西航空、巴拿马航空、挪威航空 |
| 全球航空 | 11 | 达美、美联航、美国航空、汉莎、法荷航 |
| 机场 | 13 | 上海机场、首都机场、马来西亚机场、法兰克福机场、巴黎机场集团 |
| 保险金融 | 16 | 中国平安、中国太保、中国人保、马来亚银行、慕尼黑再保险 |
| 酒店旅游 | 16 | 携程、Expedia、Booking、万豪、洲际酒店、香格里拉 |

前两层共 13 家公司构成波动率 DiD 的**处理组**，其余 62 家为对照组。

**因子数据**：French 区域 FF3/FF5 因子（北美、欧洲、日本、亚太）与 JKP 国别因子（中国、马来西亚、韩国、土耳其、泰国），以及美元兑各本币日度汇率。仓库只包含清洗后的分析用文件。

## 研究设计

```mermaid
flowchart LR
    A[("价格 · 基准<br/>因子 · 汇率")]:::data --> B["第3章<br/>数据对齐与描述"]
    B --> C["第4章<br/>事件研究"]:::core
    B --> D["第5章<br/>DCC 与 Forbes-Rigobon<br/>传染检验"]:::core
    B --> E["第6章<br/>波动率<br/>AVR 与 DiD"]:::core
    B --> F["第7章<br/>GARCH-VaR<br/>回测"]:::core
    C & D & E & F --> G["第8章<br/>功效与 MDE"]
    G --> H(["第9章<br/>主结果汇总"]):::out
    classDef data fill:#0d2a4d,color:#fff,stroke:#7fb3ff
    classDef core fill:#e8f1ff,stroke:#3b6fb6,color:#0d2a4d
    classDef out fill:#ff6b6b,color:#fff,stroke:#c94747
```

| 章节 | 回答的问题 | 方法 |
|---|---|---|
| **第3章** 数据 | 收益数据有什么特征？ | 本地交易日历收益、描述统计、ARCH-LM |
| **第4章** 价格 | 是否发生重新定价？ | 市场模型事件研究，8 个窗口；Corrado、自助法、日历安慰剂 + BH-FDR；Plain-CS / Patell / BMP / **ADJ-BMP**；HC3 暴露梯度回归；FF3/FF5 美元超额收益模型 |
| **第5章** 传染 | 相关性是否跳升？ | 19 个核心资产对的两两 DCC-GARCH(1,1)；Forbes-Rigobon 异方差校正检验 |
| **第6章** 波动率 | 风险是否持续上升？ | 特质波动放大比 AVR；处理组–对照组 DiD（9,999 次置换）；规模交互 |
| **第7章** 尾部风险 | VaR 模型是否可靠？ | GARCH(1,1)，按惩罚 BIC 在正态 / t / 偏 t 中选择分布；95%–99.5% 扩展窗口样本外 VaR；Kupiec、Christoffersen、Kratz 多水平检验 |
| **第8章** 功效 | 有没有能力检出效应？ | 80% 功效下的最小可检测效应（MDE），与文献合理效应量比较 |

<details>
<summary><b>关键设计</b></summary>

- **混淆事件**：MH17 是同一家航空公司的第二次灾难，位于事件后约第 87–90 个交易日。所有安慰剂抽样都排除它，确认性窗口限定在事件后 +60 日以内；延伸到 +120 日的窗口跨越 MH17，只作参考。
- **截面相关**：所有公司共用同一事件日，异常收益相互相关。因此以 ADJ-BMP（Kolari-Pynnönen 校正）为聚合层面的主检验，MDE 也在同一口径下计算。
- **收盘时差**：同一区域上市的资产对用同步收益，跨区域的资产对用两日重叠收益。
- **区域按上市地划分**：基准指数、因子区域和资产对齐都按上市交易所确定（ADR 归美洲；香港上市的 H 股用亚太因子）；新兴市场上市的公司使用 JKP 国别因子，不用发达市场因子代替。
- **功效判定**：显著的效应直接报告；不显著时比较 MDE 与合理效应量，区分“有信息的零结果”和“功效不足”。
- **可复现**：统一随机种子 3702014，各检验使用相互独立的随机数流；依赖版本锁定在 `requirements.txt`。

完整公式与参数见 [METHODS_cn.md](docs/METHODS_cn.md)。

</details>

## 主要结果

<p align="center">
  <img src="results/figures/figure4_1_event_time_caar.png" alt="事件时间累计平均异常收益" width="92%"/>
</p>

**图 4-1**　全样本累计平均异常收益（深蓝线）在事件后缓慢走低。阴影带是未校正截面相关的 95% 区间，在部分时段不含 0；校正截面相关后，下跌不再显著。高暴露航空公司（红线）并*没有*比其余公司（蓝线）跌得更多。+60 日之后的灰色区域包含 MH17，仅供参考。

### 各窗口的价格反应

| 窗口 | τ（交易日） | 平均 CAR | ADJ-BMP p | 状态 |
|---|:-:|--:|:-:|---|
| short | [−1, +1] | −0.36% | 0.590 | 确认性 |
| sym3 | [−3, +3] | +0.36% | 0.495 | 确认性 |
| sym5 | [−5, +5] | +0.11% | 0.761 | 确认性 |
| med | [−5, +10] | −0.67% | 0.646 | 确认性 |
| **long** | **[−5, +30]** | **−2.37%** | **0.203** | **确认性（主结果）** |
| post20 | [+1, +20] | −0.14% | 0.984 | 确认性 |
| post60 | [+1, +60] | −1.58% | 0.624 | 确认性 |
| post120 | [+1, +120] | −5.94% | 0.156 | 跨越 MH17，仅供参考 |

校正后没有任何窗口显著。若不校正，长窗口看起来是显著的（Plain-CS p = 0.023），这说明对单一日期事件做截面相关校正十分必要。

### 传染、尾部风险与功效

| 图 5-1 核心资产对 DCC 路径 | 图 7-2 多水平 VaR 覆盖 |
|:-:|:-:|
| <img src="results/figures/figure5_1_core_pair_dcc_path.png" alt="核心资产对 DCC"/> | <img src="results/figures/figure7_2_multilevel_var_coverage.png" alt="多水平 VaR 覆盖"/> |
| 东航–国航的条件相关在 MH370 前后没有结构性跳升 | 各水平突破率均高于名义值：5.6% · 3.0% · 1.34% · 0.76% |

<p align="center">
  <img src="results/figures/figure8_1_power_mde_forest.png" alt="功效森林图" width="80%"/>
</p>

**图 8-1**　每个点是该检验在 80% 功效下的最小可检测效应与合理效应量之比。点落在 1× 右侧（阴影一侧）表示该检验很可能检不出现实规模的效应；颜色表示功效判定结果。

<details>
<summary><b>更多图形：数据覆盖与 VaR 边界</b></summary>

| 图 3-1 数据覆盖 | 图 7-1 GARCH VaR 边界 |
|:-:|:-:|
| <img src="results/figures/figure3_1_data_coverage_heatmap.png" alt="数据覆盖热力图"/> | <img src="results/figures/figure7_1_garch_var_boundary.png" alt="GARCH VaR 边界"/> |
| 按上市地区域展示公司 × 交易日的数据可得性，标出 MH370 与 MH17 | 马来西亚机场的实际收益与样本外 95%、99% VaR |

</details>

<details>
<summary><b>第3章 数据特征</b></summary>

日收益普遍呈厚尾，峰度中位数为 7.3；75 家公司中有 58 家在 5 阶 ARCH-LM 检验下拒绝“无 ARCH 效应”的原假设，支持后续采用 GARCH 类模型。

</details>

<details>
<summary><b>第4章 价格冲击</b></summary>

- 长窗口 [−5,+30]：平均 CAR **−2.37%**。不校正截面相关时显著（Plain-CS p=0.023，BMP p=0.038），校正后不显著（**ADJ-BMP p=0.203**）。
- 短窗口（[−1,+1] 至 [−5,+5]）没有可检出的反应。
- 事件后 120 日：CAR −5.94%（ADJ-BMP p=0.156）；该窗口跨越 MH17，仅供参考。
- 公司层面经 FDR 校正后，所有窗口的拒绝数均为 0。
- 暴露梯度斜率 0.007（p=0.73）；规模对照与渠道效应均不显著。
- 替代估计窗下，扩展窗口 [−5,+40] 的 CAR 为 −3.0% 和 −2.7%，方向一致。
- FF3/FF5 美元超额收益模型下，长窗口 CAAR 为 −2.55% 和 −1.79%（ADJ-BMP p=0.24、0.38），FDR 拒绝数为 0，结论不依赖正常收益模型的设定。

</details>

<details>
<summary><b>第5章 传染</b></summary>

- 不受 MH17 干扰的窗口（w40、w60）：Forbes-Rigobon **0/38** 拒绝。异方差校正后的相关变化为负（w40 −0.168，w60 −0.062），属于相依而非传染。
- DCC：三个窗口的条件相关变化均值为 −0.008 至 −0.016，FDR 拒绝数 **0/57**；改用事件前相关目标后仍为 0。
- 只有跨越 MH17 的 90 日窗口中，亚航–慕尼黑再保险被拒绝（FDR p=0.029），对应马航的灾难簇，而非 MH370 本身。

</details>

<details>
<summary><b>第6章 波动率</b></summary>

- 60 日确认性窗口：平均 logAVR **−0.154**（t≈−4.2），仅 28% 的公司 AVR 大于 1。前窗缩短后降幅收窄到 −0.06 至 −0.14，说明这反映的是 2013 年下半年较高波动的基期，而非事件效应。120 日参考窗口结果相同（−0.156，25%）。
- 处理组（13 家高暴露航空）与对照组的 DiD 为 **−0.091**（置换 p=0.343），相对市场的 DiD 为 0.035（p=0.732）；120 日下为 −0.038（p=0.665）和 0.130（p=0.175）。
- 规模对照与交互项均不显著。

</details>

<details>
<summary><b>第7章 尾部风险</b></summary>

- 分布选择：Student-t 62 家、正态 8 家、偏 t 5 家；α+β 中位数 0.946；4 家公司触及持续性边界。
- 样本外 VaR 汇总突破率：95% 水平 5.6%，97.5% 水平 3.0%，99% 水平 1.34%，99.5% 水平 0.76%，均高于名义值。
- Kratz 多水平检验（Nass 校正）下 **21/75** 家公司被拒绝。

</details>

<details>
<summary><b>第8章 统计功效</b></summary>

- 聚合 CAR 的 MDE：4.7%（长窗口）和 11.5%（事件后 120 日），均高于 3% 的合理效应量。
- 暴露梯度与规模调节的 MDE 是合理效应量的 3 到 7 倍。
- 波动率 DiD（60 日）的 MDE 为 0.27，是合理效应量 0.10 的 2.7 倍。
- DCC 相关变化：跨区域资产对的 MDE 为 0.054，构成有信息的零结果；区域内资产对的 MDE 为 0.100，处于临界，判为功效不足。
- 99% VaR 的 Kupiec 检验对“真实突破率 1.5%”的检出功效仅 0.33。

</details>

## 稳健性检验

| 检验 | 排除的解释 | 结果 |
|---|---|---|
| 日历安慰剂（999 个伪事件，排除 MH17） | 结果来自普通的市场漂移 | 公司层面 FDR 拒绝数为 0 |
| Corrado 秩检验与自助法 | 异常收益非正态 | 结论相同 |
| 替代估计窗 | 对估计期的敏感性 | 方向相同，幅度相近 |
| FF3/FF5 美元超额收益模型 | 依赖市场模型的设定 | −2.55% / −1.79%，不显著 |
| DCC 事件前相关目标 | 相关水平受事件后数据影响 | FDR 拒绝数仍为 0 |
| 缩短 AVR 前窗 | 2013 年高波动基期 | 波动下降幅度收窄 |
| 相对市场的 DiD | 全市场波动变化 | 不显著 |

## 局限

- **单一事件、单一日期**：所有公司共用同一事件日，有效样本约 28 个独立观测，无法排除小规模效应。
- **MH17 限制了观察期**：四个月后的第二次灾难，使干净的推断只能延伸到事件后 +60 个交易日。
- **全球交易时段不同**：重叠收益能缓解但不能完全消除区域间的收盘时差。
- **免费价格数据**：使用 Yahoo Finance 复权收盘价；交易清淡的日子表现为缺失观测（见图 3-1）。

## 快速开始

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

完整运行约 4–7 分钟，**35 张表**写入 `results/tables/`，**6 幅图**写入 `results/figures/`，运行环境与耗时记录在 `results/logs/run_manifest.json`。加上 `--run-all-pair-screening` 可附加全部资产对的 DCC/FR 探索性筛查（耗时较长）。

| 建议先看 | 文件 |
|---|---|
| 主结果汇总 | [`table9_1_headline_results.csv`](results/tables/table9_1_headline_results.csv) |
| 聚合 CAR 检验 | [`table4_1_aggregate_caar_tests.csv`](results/tables/table4_1_aggregate_caar_tests.csv) |
| 传染检验 | [`table5_1_forbes_rigobon.csv`](results/tables/table5_1_forbes_rigobon.csv) · [`table5_2_dcc_core_pairs.csv`](results/tables/table5_2_dcc_core_pairs.csv) |
| 波动率 DiD | [`table6_2_volatility_did.csv`](results/tables/table6_2_volatility_did.csv) |
| VaR 回测 | [`table7_2_var_backtests.csv`](results/tables/table7_2_var_backtests.csv) · [`table7_3_multilevel_var.csv`](results/tables/table7_3_multilevel_var.csv) |
| 功效与 MDE | [`table8_1_power_mde.csv`](results/tables/table8_1_power_mde.csv) |
| 全部结果表说明 | [`results_index_cn.csv`](results/results_index_cn.csv) |

## 项目结构

<details>
<summary><b>目录树</b></summary>

```
BlackSwanMH370/
├── README.md                     项目说明（英文，仓库首页）
├── README_cn.md                  项目说明（中文）
├── requirements.txt
├── LICENSE                       MIT 许可证（代码与文档）
├── CITATION.cff                  引用信息
├── .github/workflows/tests.yml   CI：每次推送自动运行单元测试
├── assets/                       README 横幅图与社交预览图
├── docs/
│   ├── METHODS_en.md / _cn.md    方法与模型说明
│   └── file_inventory_en.csv / _cn.csv  全部文件清单
├── mh370_study/                  分析代码（注释为中英对照）
│   ├── config.py                 参数与路径
│   ├── stats_utils.py            公共统计函数
│   ├── data_alignment.py         第3章
│   ├── event_study.py            第4、6章
│   ├── factor_models.py          第4章 表4-4
│   ├── contagion_tests.py        第5章
│   ├── garch_var.py              第7章
│   ├── robustness.py             表4-3、5-3
│   ├── power_mde.py              第8章
│   ├── headline_summary.py       第9章
│   ├── figures.py                图形
│   └── run_all.py                一键运行
├── data/
│   ├── metadata/                 样本清单、基准配对表、基准清单
│   ├── prices/companies/         75 家公司日度价格
│   ├── prices/benchmarks/        17 个基准指数
│   ├── factors/french/           French 区域 FF3/FF5 因子
│   ├── factors/jkp/              JKP 国别 FF3/FF5 因子
│   └── fx/                       汇率
├── results/
│   ├── results_index_en.csv / _cn.csv  结果表索引
│   ├── tables/                   35 张结果表
│   ├── figures/                  6 幅图
│   └── logs/run_manifest.json    运行环境与耗时
└── tests/                        55 个单元测试
```

</details>

<details>
<summary><b>命名规则</b></summary>

- **公司价格文件**：`<代码>_<公司名>.csv`，代码中的“.”替换为“_”，例如 `0753_HK_Air_China.csv`。
- **基准指数文件**：`<指数代码>_<指数名>.csv`，例如 `HSI_Hang_Seng_Index.csv`。
- **因子文件**：`<区域>_<FF3|FF5>_daily_decimal.csv`；JKP 文件为 `JKP_<国家>_<FF3|FF5>_daily_decimal.csv`，例如 `JKP_mys_FF3_daily_decimal.csv`。
- **结果表**：以论文表号或章节开头，例如 `table4_1_…`、`ch5_…`、`appendix_…`。
- **说明类文件**：放在 `docs/` 下，中文版以 `_cn` 结尾，英文版以 `_en` 结尾（两份 README 留在根目录，英文版为 `README.md`）。

</details>

## 数据来源与致谢

| 数据 | 来源 | 用途 |
|---|---|---|
| 75 家公司与 17 个基准指数的日度价格 | Yahoo Finance（复权收盘价） | 收益、市场模型、GARCH |
| 区域 FF3/FF5 因子 | [Kenneth R. French 数据库](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | 北美、欧洲、日本、亚太上市公司的多因子模型 |
| 国别因子 | [JKP Global Factor Data](https://jkpfactors.com/)（Jensen, Kelly & Pedersen, 2023） | 中国、马来西亚、韩国、土耳其、泰国上市公司的多因子模型 |
| 汇率 | Yahoo Finance：`data/fx/` 中的美元日度汇率（仓库中未单独记录） | 多因子模型的美元换算 |

感谢 Kenneth R. French 以及 Theis Jensen、Bryan Kelly、Lasse Pedersen 公开提供因子数据。第三方数据仍受各提供方的使用条款约束。方法相关的参考文献见 [docs/METHODS_cn.md](docs/METHODS_cn.md) 第 9 节。

## 引用

GitHub 会根据 [`CITATION.cff`](CITATION.cff) 在页面右侧显示 **Cite this repository** 按钮。BibTeX 格式：

```bibtex
@software{blackswanmh370,
  author = {shuaixia117},
  title  = {MH370 as a Black Swan: How an Aviation Disaster Hit Global Capital Markets},
  year   = {2026},
  url    = {https://github.com/shuaixia117/BlackSwanMH370}
}
```

## 许可证

代码与文档以 [MIT 许可证](LICENSE) 发布；`data/` 中的数据不在此范围内（见上文）。
