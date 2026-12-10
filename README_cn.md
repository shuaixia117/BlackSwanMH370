<div align="center">

# MH370 黑天鹅：一次航空灾难如何冲击全球资本市场

**75 家上市公司 · 23 个国家或地区 · 6 套计量框架 · 一条命令复现全部结果**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-55%20passed-2ea44f)
![Tables](https://img.shields.io/badge/results-35%20tables%20%C2%B7%206%20figures-informational)
![Seed](https://img.shields.io/badge/seed-3702014-lightgrey)

[English](README.md) · [方法与模型](METHODS_cn.md) · [一致性核验报告](CONSISTENCY_AUDIT_cn.md)

</div>

![事件时间累计平均异常收益](results/figures/figure4_1_event_time_caar.png)

> **一句话结论**：市场把 MH370 视为一次局部、温和的冲击。股价平均下跌约 2.4%，但与截面相关带来的噪声无法区分；资产之间没有传染，也没有 MH370 特有的波动放大。单一日历事件的有效独立样本有限（N_eff≈28），因此对中小规模效应的零结果应理解为“功效不足”，而不是“效应不存在”。

## 结论速览

马来西亚航空 MH370 航班于 2014 年 3 月 8 日失联。本项目以 2014-03-10（失联后首个交易日）为事件日，回答五个问题：

| 研究问题 | 回答 | 关键证据 |
|---|---|---|
| 股价是否显著重估？ | 方向为负，校正截面相关后不显著 | CAR[−5,+30] = **−2.37%**，ADJ-BMP p = 0.203 |
| 是否发生传染？ | 否，属于正常相依 | Forbes-Rigobon **0/38**，DCC **0/57**（FDR 后） |
| 特质波动是否放大？ | 否 | 60 日 DiD = **−0.091**，置换 p = 0.343 |
| GARCH-VaR 能否覆盖尾部？ | 部分公司覆盖不足 | Kratz 多水平检验 **21/75** 拒绝 |
| 统计功效是否足够？ | 多数检验功效不足 | CAR 的 MDE 为 **4.7%**，高于 3% 的合理效应 |

## 研究设计

```mermaid
flowchart LR
    A["价格、基准、因子、汇率<br/>2012–2016"] --> B["第3章<br/>数据对齐与描述"]
    B --> C["第4章<br/>事件研究"]
    B --> D["第5章<br/>DCC 与 FR 传染"]
    B --> E["第6章<br/>波动率 AVR 与 DiD"]
    B --> F["第7章<br/>GARCH-VaR 回测"]
    C & D & E & F --> G["第8章<br/>功效与 MDE"]
    G --> H["第9章<br/>结论汇总"]
```

- **混淆事件**：2014-07-17 的 MH17 空难是同一家航空公司的第二次灾难，位于事件后约第 87–90 个交易日。所有安慰剂抽样都排除它，确认性窗口限定在事件后 +60 日以内；跨越 MH17 的 120 日窗口只作参考。
- **截面相关**：同一日历事件下各公司的异常收益相互相关，因此以 ADJ-BMP（Kolari-Pynnönen 校正）为主检验，MDE 也在同一口径下计算。
- **收盘时差**：同一上市地区域内的资产对用同步收益，跨区域的资产对用两日重叠收益。
- **稳健性**：日历安慰剂（伪事件窗口不与真实窗口重叠，也不覆盖 MH17±5 日）、替代估计窗、FF3/FF5 美元超额收益多因子模型（因子区域按上市交易所分配，新兴市场上市的公司使用 JKP 国别因子）。
- **功效判定**：先看观测效应是否显著；不显著时比较 MDE 与合理效应量，区分“有信息的零结果”和“功效不足”。
- **可复现**：统一随机种子 3702014，各检验使用相互独立的随机数流；依赖版本锁定在 `requirements.txt`。

## 数据

| 类别 | 内容 |
|---|---|
| 样本公司 | 75 家，23 个国家或地区，16 种货币 |
| 行业渠道 | 航空 30 · 酒店旅游 16 · 保险金融 16 · 机场 13 |
| 暴露梯度 | 直接暴露 4 · 亚太航空 9 · 区域航空 6 · 全球航空 11 |
| 规模 | 大型 51 · 中小型 24 |
| 市场基准 | 17 个本地指数，每家公司配对其上市地指数 |
| 多因子 | French 区域 FF3/FF5 因子（北美、欧洲、日本、亚太）；JKP 国别因子（中国、马来西亚、韩国、土耳其、泰国） |
| 汇率 | 美元兑各本币日度汇率 |
| 价格来源 | Yahoo Finance 复权收盘价，样本期 2012-01-03 至 2016-12-30 |

仓库只包含清洗后的分析用文件，不含原始下载文件。French Developed 文件与 JKP 单因子文件仅供参考，代码未使用。

## 主要结果

上方首图为**图 4-1**：全样本累计平均异常收益（黑线）在事件后缓慢走低。灰色带是未校正截面相关的 95% 区间，在部分时段不含 0；校正截面相关后，长窗口的下跌不再显著。高暴露航空公司（红线）并没有比低暴露组（蓝线）跌得更多。

| 图 5-1 核心资产对 DCC 路径 | 图 7-2 多水平 VaR 覆盖 |
|---|---|
| ![核心资产对 DCC](results/figures/figure5_1_core_pair_dcc_path.png) | ![多水平 VaR 覆盖](results/figures/figure7_2_multilevel_var_coverage.png) |
| 东航–国航的条件相关在 MH370 前后没有结构性跳升 | 四个水平上 VaR 突破率都高于名义值 |

![功效森林图](results/figures/figure8_1_power_mde_forest.png)

**图 8-1** 红点（80% 功效下的 MDE）落在蓝点（合理效应量）右侧，表示该检验功效不足。

<details>
<summary><b>第3章 数据特征</b></summary>

日收益普遍呈厚尾，峰度中位数为 7.3；75 家公司中有 58 家在 5 阶 ARCH-LM 检验下拒绝“无 ARCH 效应”的原假设，支持后续采用 GARCH 类模型。

</details>

<details>
<summary><b>第4章 价格冲击</b></summary>

- 长窗口 [−5,+30] 的平均 CAR 为 **−2.37%**：不校正截面相关时显著（Plain-CS p=0.023，BMP p=0.038），校正后不显著（**ADJ-BMP p=0.203**）。
- 短窗口（[−1,+1] 至 [−5,+5]）没有可检出的反应。
- 事件后 120 日 CAR 为 −5.94%（ADJ-BMP p=0.156）；该窗口跨越 MH17，仅供参考。
- 公司层面经 FDR 校正后，所有窗口的拒绝数均为 0。
- 暴露梯度斜率 0.007（p=0.73）；规模对照与渠道效应均不显著。
- 替代估计窗下，扩展窗口 [−5,+40] 的 CAR 为 −3.0% 和 −2.7%，方向一致（窗口更长，不与 −2.37% 直接比较）。
- FF3/FF5 美元超额收益模型下，长窗口 CAAR 为 −2.55% 和 −1.79%（ADJ-BMP p=0.24、0.38），FDR 拒绝数均为 0，结论不依赖正常收益模型的设定。

</details>

<details>
<summary><b>第5章 传染</b></summary>

- 在不受 MH17 干扰的窗口（w40、w60）中，Forbes-Rigobon 检验 **0/38** 拒绝；异方差校正后的相关变化为负（w40 −0.168，w60 −0.062），属于相依而非传染。
- DCC 三个窗口的条件相关变化均值为 −0.008 至 −0.016，FDR 拒绝数 **0/57**；改用事件前相关目标后仍为 0。
- 只有跨越 MH17 的 90 日窗口中，亚航–慕尼黑再保险（5099.KL–MUV2.DE）被拒绝（FDR p=0.029），对应马航的灾难簇，而非 MH370 本身。

</details>

<details>
<summary><b>第6章 波动率</b></summary>

- 事件后 60 日（确认性窗口）的平均 logAVR 为 **−0.154**（t≈−4.2），仅 28% 的公司 AVR 大于 1。前窗缩短后降幅收窄到 −0.06 至 −0.14，说明这反映的是 2013 年下半年较高波动的基期，而非事件效应。120 日参考窗口结果相同（−0.156，25%）。
- 处理组（13 家高暴露航空）与对照组的 DiD 为 **−0.091**（置换 p=0.343），相对市场的 DiD 为 0.035（p=0.732）；120 日参考窗口下为 −0.038（p=0.665）和 0.130（p=0.175）。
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

- 聚合 CAR 的 MDE 为 4.7%（长窗口）和 11.5%（事件后 120 日），均高于 3% 的合理效应量。
- 暴露梯度与规模调节的 MDE 是合理效应量的 3 到 7 倍。
- 波动率 DiD（60 日）的 MDE 为 0.27，是合理效应量 0.10 的 2.7 倍。
- DCC 相关变化：跨区域资产对的 MDE 为 0.054，构成有信息的零结果；区域内资产对的 MDE 为 0.100，处于临界，判为功效不足。
- 99% VaR 的 Kupiec 检验对“真实突破率 1.5%”的检出功效仅 0.33。

</details>

## 快速开始

```bash
pip install -r requirements.txt
```

```bash
python -m mh370_study.run_all
```

```bash
python -m pytest -q
```

完整运行约 4–7 分钟，35 张表和 6 幅图写入 `results/`，运行环境与耗时记录在 `results/logs/run_manifest.json`。加上 `--run-all-pair-screening` 可附加全部资产对的 DCC/FR 探索性筛查（耗时较长）。

## 方法一览

| 章节 | 方法 |
|---|---|
| 第3章 | 本地交易日历收益、描述统计、ARCH-LM |
| 第4章 | 市场模型事件研究（估计窗 [−210,−30]，8 个窗口）；Corrado、自助法、日历安慰剂 + BH-FDR；Plain-CS / Patell / BMP / ADJ-BMP；HC3 暴露梯度回归；FF3/FF5 美元超额收益模型 |
| 第5章 | 19 个核心资产对的两两 DCC-GARCH(1,1)；Forbes-Rigobon 异方差校正检验 |
| 第6章 | 特质波动放大比 AVR；处理组–对照组 DiD 置换检验；规模交互回归 |
| 第7章 | GARCH(1,1)，按惩罚 BIC 在正态 / t / 偏 t 中选择分布；扩展窗口样本外 VaR；Kupiec、Christoffersen、Kratz 多水平检验 |
| 第8章 | 80% 功效下的最小可检测效应（MDE），与文献合理效应量比较 |

公式、参数与检验细节见 [METHODS_cn.md](METHODS_cn.md)。

<details>
<summary><b>项目结构</b></summary>

```
BlackSwanMH370/
├── README.md                     项目说明（英文，仓库首页）
├── README_cn.md                  项目说明（中文）
├── METHODS_cn.md / METHODS_en.md 方法与模型说明
├── CONSISTENCY_AUDIT_cn.md / _en.md  一致性核验报告
├── file_inventory_cn.csv / _en.csv   全部文件清单
├── requirements.txt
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
│   ├── metadata/                 样本清单、配对表、基准清单、因子区域映射
│   ├── prices/companies/         75 家公司日度价格
│   ├── prices/benchmarks/        17 个基准指数
│   ├── factors/french/           French 区域因子
│   ├── factors/jkp/              JKP 国别因子
│   └── fx/                       汇率
├── results/
│   ├── results_index_cn.csv / _en.csv  结果表索引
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
- **因子文件**：`<区域>_<FF3|FF5>_daily_decimal.csv`；JKP 单因子文件为 `JKP_<国家>_<主题>_daily_vw_cap.csv`。
- **结果表**：以论文表号或章节开头，例如 `table4_1_…`、`ch5_…`、`appendix_…`。
- **说明类文件**：中文版以 `_cn` 结尾，英文版以 `_en` 结尾。

</details>
