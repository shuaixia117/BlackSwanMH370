# Consistency Audit Report

[中文版](CONSISTENCY_AUDIT_cn.md) · [Back to README](README_en.md)

This report records a consistency audit of the project. It checked the code, the Chinese and English README and METHODS, the metadata, the 35 result tables and the 6 figures. It found 15 inconsistencies, all now fixed. For each one, this report gives the problem, the fix and the effect on the results.

---

## 1. Scope and method

- **Docs vs. results:** every number in the README was checked against the tables in `results/tables/`.
- **Docs vs. code:** every formula, parameter and test rule in METHODS was checked against the implementation in `mh370_study/`.
- **Metadata vs. data:** the sample tables in `data/metadata/` were checked firm by firm against the price files (dates, observation counts, pairings, factor regions).
- **Chinese vs. English:** the two versions of README and METHODS were compared section by section.
- **Reproduction:** an environment built from the versions pinned in `requirements.txt` passes all unit tests. A separate rerun of Chapter 4 matched the tables in the repository exactly. After each round of fixes, `python -m mh370_study.run_all` was run in full.

**Already consistent at audit time:** every headline number in the README matched the result tables. The sample size (75 firms, 23 countries or territories, 16 currencies, 17 benchmarks, 35 tables, 6 figures) and the file inventories matched the repository.

---

## 2. Findings and fixes

### 2.1 Substantive issues (items 1–6)

| # | Problem | Fix | Effect on results |
|---|---|---|---|
| 1 | Fig. 5-1 is titled "core-pair DCC path" but plotted Korean Air–Shangri-La (003490.KS–0069.HK), which is not one of the 19 core pairs | Take the first fittable pair in core-pair order; add the MH17 marker | Now China Eastern–Air China (0670.HK–0753.HK) |
| 2 | Table 9-1: the DiD row borrowed the MDE of the full-sample logAVR mean test; the contagion row paired a DCC MDE with the Forbes-Rigobon estimate | Add a proper treated-vs-control DiD MDE; the FR row no longer reports an MDE and points to Table 8-1 | DiD MDE 0.094 → 0.273 (60-day window) |
| 3 | Table 8-1 called the cross-region DCC shift "significant", contradicting Chapter 5 (not significant after FDR); the power placebo did not exclude MH17 | Placebo rules now match the Chapter 5 long window (post window [0,+60], MH17±5 excluded); targets that have a primary-inference p value take significance from it | Cross-region pairs: significant → informative null (MDE 0.054). Intra-region pairs: MDE 0.099 → 0.100, informative null → underpowered (borderline) |
| 4 | The `Interpretation` column of Table 5-1 used the uncorrected p value and labelled AirAsia–Munich Re (w60) "contagion", contradicting the 0/38 conclusion | The column now follows the FDR result; the uncorrected flag moved to `Raw_p_below_5pct_uncorrected` | 0/38 in both w40 and w60; only that pair in w90 remains contagion |
| 5 | The README limits confirmatory windows to +60, but MH17 falls about 87–90 trading days after the event, and post120 CAR, AVR_120, the DiD and the size-interaction regression all used [+1,+120] | Every window is flagged per firm when it covers MH17±5; post120 in Table 4-1 is marked reference-only; the volatility tests now use [+1,+60] as the confirmatory window and keep 120 days as reference | 60 days: logAVR −0.154 (t≈−4.2), DiD −0.091 (p=0.343); conclusion unchanged; 120-day numbers unchanged |
| 6 | The market-model CAR variance summed daily variances only and dropped the cross-day covariance (L_W/L instead of L_W²/L), unlike the full formula used for the factor models | Use the full formula σ²[L_W + L_W²/L + (Σ(R_m − R̄_m))²/SS_m], identical to ι'X_W(X'X)⁻¹X_W'ι | BMP and ADJ-BMP essentially unchanged (long window 0.038 / 0.203); Patell long window p 0.051 → 0.074, post120 0.006 → 0.034 |

### 2.2 Docs vs. code (items 7–11)

| # | Problem | Fix | Effect on results |
|---|---|---|---|
| 7 | FX fill direction: README and code use a forward fill; METHODS said "nearest later value" | METHODS now says "forward fill, at most 4 calendar days back" | None (wording only) |
| 8 | The README called the −3.0% / −2.7% alternative-estimation-window figures the "long-window CAR"; the window is actually [−5,+40] | State the window and note it is not directly comparable with −2.37% | None |
| 9 | Chinese README mistranslated the ARCH-LM null hypothesis | Now reads "rejects the null of no ARCH effects" | None |
| 10 | Inconsistent region rules: asset alignment, Fig. 3-1 and the regression fixed effects used country of domicile (ADRs assigned to Asia or Europe), while factor models and benchmarks used the listing market; H shares were benchmarked to the Hang Seng but given JKP China factors | Asset alignment, Fig. 3-1 and factor regions now all follow the listing exchange (ADRs → Americas, H shares → French Asia Pacific factors); regression region fixed effects stay by domicile (economic exposure), documented in METHODS | Factor-model long-window CAAR: FF3 −2.08% → −2.55% (ADJ-BMP p 0.31 → 0.24), FF5 −1.55% → −1.79% (p 0.45 → 0.38); still 0 FDR rejections. No core pair contains an ADR, so DCC/FR are unchanged |
| 11 | The README listed French Developed files and JKP single-factor files that the code never reads | README, METHODS and the inventories mark them "reference only; not used by the code"; also noted that raw downloads are not in the repository | None |

### 2.3 Metadata and minor issues (items 12–15)

| # | Problem | Fix |
|---|---|---|
| 12 | `factor_region_map.csv` was stale and not read by the code; the Malaysia, Korea, Thailand and Turkey rows had copied China's note | Regenerated from the run output; the inventory says it is a copy of a result table |
| 13 | `company_sample.csv`: `pre_event_observation_count` counted only trading days after 2013-04-08 (e.g. Air China 225, actually 536); JAL's first price date was given as 2012-01-04 (actually 2012-09-19, its relisting); file paths pointed to directories that do not exist | Dates and counts recomputed from the price files (pre = before the event day, post = after); paths now point to the repository; raw-file paths cleared; `benchmark_sample.csv` treated the same way |
| 14 | The command in `run_manifest.json` appeared not to match the README | On review this is how `python -m` records the command, so not a real issue; the manifest now records the full command as executed |
| 15 | Minor: mixed-case GARCH distribution names; Fig. 7-1 in-sample bound used the normal 1.645; Table 6-4 size comparison and interaction regression used different horizons; factor-model Patell reused the market-model degrees of freedom; future pandas versions no longer sort dates on concat | Distribution names unified as `normal`/`studentst`/`skewt`; Fig. 7-1 uses the selected distribution's quantile and mean; Table 6-4 uses logAVR60 throughout; Patell uses (L−p)/(L−p−2) (p=2 market model, 4 FF3, 6 FF5); date concatenation sorts explicitly |

---

## 3. Verification after the fixes

- **Unit tests:** increased from 48 to 55, all passing. The new tests cover: Fig. 5-1 pair choice, FR interpretation following FDR, power verdicts using the primary p value, CAR variance matching the matrix formula, flagging of windows that cover MH17, listing-market regions and factor assignment, and Patell degrees of freedom.
- **Full reruns:** `run_all` was run in full after each round of fixes, and old and new tables were compared one by one to confirm that only the expected tables changed.
- **README numbers:** checked again against the result tables after the fixes; all match.

**About GARCH numerical differences:** on the machine used for this audit, the GARCH optimizer converged to slightly different solutions even with identical package versions (single firms differ by one exceedance, p values by about 0.01, DCC parameters by about 10⁻⁶). This is a numerical platform difference unrelated to the fixes. Every number reported in the README (62/8/5, 0.946, 5.6%/3.0%/1.34%/0.76%, 21/75, DCC 0/57) is unchanged.

---

## 4. Summary of changes to the main results

| Result | Before | After |
|---|---|---|
| Aggregate CAR [−5,+30] | −2.37%, ADJ-BMP p=0.203 | Unchanged (p=0.203) |
| FF3 / FF5 long-window CAAR | −2.08% / −1.55% (p=0.31 / 0.45) | −2.55% / −1.79% (p=0.24 / 0.38) |
| Contagion (FR, w40/w60) | 0/38, but one pair labelled "contagion" in the table | 0/38, table labels consistent |
| Main volatility test | 120 days (spans MH17): logAVR −0.156, DiD −0.038 (p=0.665) | 60 days (confirmatory): logAVR −0.154, DiD −0.091 (p=0.343); 120 days kept as reference |
| Volatility DiD MDE | 0.094 (mismatched) | 0.273 (underpowered) |
| Intra-region DCC shift | MDE 0.099, informative null | MDE 0.100, borderline, judged underpowered |
| Cross-region DCC shift | Significant in Table 8-1 | Informative null (MDE 0.054) |

The overall conclusion is unchanged: markets treated MH370 as a local, moderate shock. The price decline cannot be distinguished from cross-sectionally correlated noise, there is no contagion, and there is no MH370-specific volatility amplification.

---

## 5. Noted but not changed

- The code and metadata keep labels from earlier stages (e.g. `5C_estimation_100_20`, `5E_dcc_pre_event_targeting`, "Phase 5C-Fix metadata" in the pairing table). These are names only and do not affect results.
- The post window of the w90 disaster-cluster window contains only 1–2 trading days after MH17, so it is weak evidence about a "Malaysia Airlines disaster cluster".
- The calendar placebo uses full-sample abnormal returns (including the estimation window); this is a design choice.
- Result table numbering jumps from Table 3-1 to Table 3-3, following the thesis numbering.
- The power verdict for intra-region DCC is borderline (MDE 0.1001 against a plausible effect of 0.10) and sensitive to numerical noise.
