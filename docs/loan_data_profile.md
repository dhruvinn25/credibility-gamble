# Data profile: LendingClub accepted loans, 2007–2018Q4

Source: `C:\Users\dhruv\Downloads\archive\accepted_2007_to_2018q4.csv\accepted_2007_to_2018Q4.csv`
Modelling goal: predict `loan_amnt` among accepted applications.
Profiled on the full file (no sampling) unless a section says otherwise.

---

## 1. What you must know first

1. **The target is trivially leaked by three columns.** `funded_amnt` equals `loan_amnt` in 99.91% of rows, and `installment` + `int_rate` + `term` reconstruct `loan_amnt` to within $1 in 99.84% of rows. A model given those three scores R² 0.9998. Treat any result far above R² 0.5 as a suspected leak.
2. **With honest application-time features the ceiling is modest.** An untuned gradient-boosting baseline (train 2016–2017, test 2018) reaches R² 0.39 and MAE about $6,100 without `term`, and R² 0.47 and MAE about $5,600 with it. Predicting the median gives MAE about $8,200.
3. **About a third of the columns must be dropped.** 39 columns describe what happened after the loan was issued, 4 are IDs or constants, and 9 are outputs of LendingClub's own decision or mechanical copies of the amount. That leaves 96 application-time columns plus `term` and `disbursement_method`.
4. **Missingness is mostly structural, not random.** Whole blocks of columns did not exist before 2012-08, 2015-12 and 2017-03. A column that is 38% null overall is typically 100% null before a cut-over date and 0% after.
5. **The target is a policy-bounded, heavily rounded number.** It lives in [$500, $40,000], is always a multiple of $25, and ten round values account for 45% of all loans. The upper cap moved from $25k to $35k (Feb 2011) to $40k (Mar 2016).
6. **Joint applications break the income and DTI columns.** For joint loans `annual_inc` can be 0 and `dti` can be 999 or null; the usable values are in `annual_inc_joint` and `dti_joint`.
7. **The file is not in date order and contains 33 junk rows.** It is a concatenation of quarterly exports with summary lines left in.

---

## 2. Overview

| Property | Value |
|---|---|
| File size | 1.675 GB CSV |
| Rows | 2,260,701 raw; **2,260,668 loans** after removing 33 junk rows |
| Columns | 151: 112 numeric, 1 ID, 25 categorical/text, 1 numeric-as-text (`term`), 11 dates, 1 fully empty |
| Grain | One row per funded loan |
| Primary key | `id`, unique. `member_id` is 100% empty |
| Issue dates | Jun 2007 to Dec 2018, 139 months, no gaps |
| Snapshot date | About March 2019 (latest `last_pymnt_d` is Mar 2019) |
| Row order | Not chronological; quarterly files concatenated starting with 2015 |
| Nulls per row | Mean 48 of 151 cells; minimum 5 |

Volume is concentrated in recent years, so early vintages carry little weight but very different rules:

| Year | Loans | Mean amount | Median | Max allowed | At max | 60-month share |
|---|---|---|---|---|---|---|
| 2007 | 603 | 8,255 | 6,000 | 25,000 | 4.2% | 0% |
| 2008 | 2,393 | 8,825 | 7,500 | 25,000 | 2.8% | 0% |
| 2009 | 5,281 | 9,833 | 8,800 | 25,000 | 2.6% | 0% |
| 2010 | 12,537 | 10,528 | 9,300 | 25,000 | 5.6% | 27% |
| 2011 | 21,721 | 12,048 | 10,000 | 35,000 | 3.2% | 35% |
| 2012 | 53,367 | 13,462 | 12,000 | 35,000 | 3.0% | 19% |
| 2013 | 134,814 | 14,707 | 13,000 | 35,000 | 3.2% | 26% |
| 2014 | 235,629 | 14,870 | 13,000 | 35,000 | 4.2% | 31% |
| 2015 | 421,095 | 15,240 | 14,000 | 35,000 | 4.7% | 33% |
| 2016 | 434,407 | 14,734 | 12,400 | 40,000 | 0.8% | 26% |
| 2017 | 443,579 | 14,845 | 12,000 | 40,000 | 2.2% | 28% |
| 2018 | 495,242 | 16,025 | 14,000 | 40,000 | 4.1% | 30% |

95.8% of rows are from 2013 onward and 60.7% from 2016 onward.

---

## 3. The target: `loan_amnt`

| Statistic | Value |
|---|---|
| Nulls | 0 |
| Min / max | 500 / 40,000 |
| Mean / median | 15,047 / 12,900 |
| Std | 9,190 |
| p1 / p5 / p25 / p75 / p95 / p99 | 1,525 / 3,250 / 8,000 / 20,000 / 35,000 / 40,000 |
| Skew | 0.78 raw; -0.66 after log |
| Distinct values | 1,572 |

Per LendingClub's data dictionary, this is the amount the borrower applied for, lowered if the credit department reduced it. It is therefore mostly a borrower choice made inside a policy envelope, which is why it is hard to predict.

**Rounding.** 100% of values are multiples of $25, 89.7% of $100, 75.6% of $500, 69.9% of $1,000 and 34.2% of $5,000. The most common values are 10,000 (8.3%), 20,000 (5.8%), 15,000 (5.5%), 12,000 (5.4%), 35,000 (3.8%) and 5,000 (3.8%). A continuous regression loss cannot reproduce this heaping.

**Censoring.** The cap was $25,000 until January 2011, $35,000 from February 2011 and $40,000 from March 2016. Between 3% and 5% of loans sit exactly on the cap in most years, so demand above the cap is unobserved. The $1,000 floor applies from late 2008.

**Shape.** Neither raw nor log is symmetric. Raw is right-skewed with a hard ceiling; log over-corrects to a left skew. Compare both rather than assuming log is better.

**Drift.** Mean amount rose from $8.3k in 2007 to $16.0k in 2018, and jumped from a $12,000 to a $14,000 median between 2017 and 2018. A constant-median predictor trained on 2016–2017 scores a negative R² (-0.16) on 2018.

---

## 4. Leakage map: role of all 151 columns

| Role | Count | Use as a feature? |
|---|---|---|
| Target | 1 | n/a |
| Mechanical copies of the target | 3 | Never |
| LendingClub decision outputs | 6 | Not if you are predicting at application time |
| Co-decided with the amount | 2 | Depends on your framing |
| Post-origination performance | 39 | Never |
| IDs, constants | 4 | No |
| Borrower-stated, application time | 12 | Yes |
| Credit bureau, primary applicant | 70 | Yes |
| Joint / second-applicant bureau | 14 | Yes, for joint loans |

**Mechanical copies (3).** `funded_amnt`, `funded_amnt_inv`, `installment`.
- `funded_amnt` differs from `loan_amnt` in only 2,065 rows, almost all 2008–2012, where the loan was partly funded (median 67% of the request). It is never larger.
- `installment` matches the standard amortization formula on `funded_amnt`, `int_rate` and `term` to within 2 cents in 99.88% of rows.

**LendingClub decision outputs (6).** `int_rate`, `grade`, `sub_grade`, `verification_status`, `verification_status_joint`, `initial_list_status`.
- These are set after the amount is known. Mean loan size rises from about $14k in grades A and B to $20.4k in grade G, alongside the 60-month share, which is 6% in grade A and 83% in grade G.
- Income verification is triggered partly by size: 37–40% of loans under $20k are "Not Verified" against 12.6% of loans from $30k to $40k (2016+).
- Adding all six to the honest baseline lifts R² from 0.47 to 0.50.

**Co-decided (2).** `term`, `disbursement_method`. The borrower picks the term together with the amount. `term` alone explains 15.5% of the variance (36 months: mean $12,746; 60 months: mean $20,738). Decide whether your use case knows the term before the amount.

**Post-origination (39).** `loan_status`, `pymnt_plan`, `out_prncp`, `out_prncp_inv`, `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `collection_recovery_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low`, `hardship_flag`, the 14 other hardship columns, `debt_settlement_flag`, `debt_settlement_flag_date` and the 5 `settlement_*` columns. Several encode the principal directly: `total_rec_prncp` equals the funded amount for 99.87% of fully paid loans.

**IDs and constants (4).** `id`, `member_id` (empty), `url` (just the id in a link), `policy_code` (always 1). `id` rises with issue date (Spearman 0.9994), so it is a hidden time proxy.

**Borrower-stated (12).** `annual_inc`, `annual_inc_joint`, `emp_title`, `emp_length`, `home_ownership`, `purpose`, `title`, `desc`, `zip_code`, `addr_state`, `application_type`, `issue_d`.

**Credit bureau (70) and joint (14).** Everything else, including `dti`, `fico_range_*`, `revol_bal`, `revol_util`, the `num_*`, `mo_sin_*`, `mths_since_*`, `tot_*`, `total_*` and `open_*` families, plus `dti_joint`, `revol_bal_joint` and the 12 `sec_app_*` columns. Per LendingClub's dictionary `dti` excludes the requested loan, so it is not a leak.

---

## 5. Baseline: how predictable is the target?

Histogram gradient boosting, 300 trees, untuned. Train on a 400k sample of 2016–2017, test on a 150k sample of 2018. Restricted to 2016+ so that every primary-applicant column is populated.

| Features | MAE | RMSE | R² |
|---|---|---|---|
| Train median | 8,183 | 10,922 | -0.16 |
| Combined income only | 7,022 | 8,872 | 0.24 |
| Income + purpose + home ownership | 6,796 | 8,661 | 0.27 |
| All application-time features, no `term` | 6,135 | 7,956 | 0.39 |
| Above + `term` | 5,616 | 7,404 | 0.47 |
| Above + LendingClub outputs | 5,408 | 7,182 | 0.50 |
| Above + `installment` (leak) | 752 | 1,234 | 0.985 |
| `installment`, `int_rate`, `term` only (leak) | 63 | 127 | 0.9998 |

- **Random splits flatter the model.** The `term` model scores R² 0.50 on a random split of 2016–2018 against 0.47 on the temporal split.
- **Errors regress to the mean.** Loans of $5k or less are over-predicted by about $5,200 on average; loans from $35k to $40k are under-predicted by about $14,300. Mean absolute percentage error is 55%.
- **Signal is concentrated.** Permutation importance (drop in R²): combined income 0.33, `term` 0.17, `purpose` 0.07, `revol_bal` 0.05, `max_bal_bc` 0.014, `total_bc_limit` 0.008. 65 of 97 features each contribute less than 0.0005.

---

## 6. Missingness

Column count by null rate: 56 under 1%, 32 at 1–5%, 5 at 5–20%, 19 at 20–80%, 38 at 80–99.9%, 1 at 100%.

### 6.1 Columns that did not exist yet

| Block | First populated | Null pattern | Columns |
|---|---|---|---|
| Bankcard and mortgage summary | 2012-03 | 100% before; 14–15% in 2012; about 1% after | `acc_open_past_24mths`, `mort_acc`, `total_bal_ex_mort`, `total_bc_limit`, `bc_util`, `bc_open_to_buy`, `percent_bc_gt_75`, `mths_since_recent_bc`. Also `mths_since_recent_inq` and `mths_since_recent_revol_delinq`, which keep their "never" nulls afterwards |
| Satisfactory accounts | 2012-06 | 100% before; 30% in 2012; 0% after | `num_sats`, `num_bc_sats` |
| Trade-line detail | 2012-08 | 100% before; 52% in 2012; about 0% after | `tot_coll_amt`, `tot_cur_bal`, `total_rev_hi_lim`, `avg_cur_bal`, `tot_hi_cred_lim`, `total_il_high_credit_limit`, the 4 `mo_sin_*` columns, 12 further `num_*` columns, `pct_tl_nvr_dlq`. Also `mths_since_last_major_derog` and `mths_since_recent_bc_dlq`, which keep their "never" nulls afterwards |
| Recent-activity detail | 2015-12 | 100% through 2014; 95% in 2015; 0% after | `open_acc_6m`, `open_act_il`, `open_il_12m`, `open_il_24m`, `mths_since_rcnt_il`, `total_bal_il`, `il_util`, `open_rv_12m`, `open_rv_24m`, `max_bal_bc`, `all_util`, `inq_fi`, `total_cu_tl`, `inq_last_12m` |
| Joint application | 2015-10 | Null for every individual loan | `annual_inc_joint`, `dti_joint`, `verification_status_joint` |
| Second applicant bureau | 2017-03 | Null for individuals and for 12,689 of the 120,710 joint loans | `revol_bal_joint`, `sec_app_*` (12) |
| Free-text description | Ends 2014 | 2% null in 2007; 94% in 2014; 100% from 2017 | `desc` |

Columns in a block share the same null mask exactly, so one "block present" indicator per block captures all of it. Imputing these with a global mean or median would invent data for years in which the field was never collected.

### 6.2 Nulls that mean "never happened" (2016+ rows)

| Column | Null | What null means |
|---|---|---|
| `mths_since_last_record` | 83.8% | No public record. Matches `pub_rec == 0` exactly in both directions |
| `mths_since_recent_bc_dlq` | 77.3% | No bankcard delinquency on file |
| `mths_since_last_major_derog` | 73.9% | 98.4% of nulls have no account ever 120+ days past due |
| `mths_since_recent_revol_delinq` | 67.3% | No revolving delinquency on file |
| `mths_since_last_delinq` | 51.3% | 99.6% of nulls have `delinq_2yrs == 0` |
| `il_util` | 14.6% | 75% of nulls have no active installment account; the rest are unexplained |
| `mths_since_recent_inq` | 11.6% | No inquiry in the window; values stop at 25 months |
| `mths_since_rcnt_il`, `mo_sin_old_il_acct` | about 3% | No installment account (`num_il_tl == 0`), near-exact match |
| `bc_util`, `bc_open_to_buy`, `percent_bc_gt_75` | about 1.2% | About 95% of nulls have no bankcard |
| `num_tl_120dpd_2m` | 4.1% | Not explained by delinquency status; treat as genuinely missing |

Fill these with an explicit "never" encoding (a flag plus a large sentinel, or leave as NaN for tree models). Do not impute a typical value.

### 6.3 Informative missingness

- **`emp_title` and `emp_length` are missing together** in 146,109 rows (6.5%). These borrowers have a median income of $43,200 against $67,000 and a mean loan of $12,118 against $15,250. The share rose from 0% in 2007–2009 to 8.5% in 2018. This is most likely a "no employer" category (retired, self-employed, not working), not a data gap.
- **`dti` is null in 1,711 rows**, all joint applications, 1,659 of them with a primary income of 0.
- **`title` is null in about 23,300 rows**, concentrated in 2016.
- **`revol_util` is null in 1,802 rows**, 1,486 of which have a zero revolving balance.
- **29 loans from 2007** lack a whole block of core credit fields (`delinq_2yrs`, `earliest_cr_line`, `open_acc`, `pub_rec`, `total_acc`, `acc_now_delinq`, `delinq_amnt`).
- **`pub_rec_bankruptcies`** is null for 97% of 2007 and 33% of 2008.

---

## 7. Defects and inconsistencies

### 7.1 File and format

| Issue | Detail | Fix |
|---|---|---|
| Junk rows | 33 rows where `id` holds text such as "Total amount funded in policy code 1: …" and every other cell is empty. They sit at the seams between quarterly files | Drop rows with a non-numeric `id` |
| Row order | Not sorted by date | Sort by `issue_d` before any time split |
| `term` | Stored as `" 36 months"` with a leading space | Extract the integer |
| `emp_length` | Text: `"< 1 year"`, `"1 year"` … `"10+ years"`. Top-coded: 33% of loans are `"10+ years"` | Map to 0–10 and keep a missing flag |
| Dates | 11 columns as `"Dec-2015"` text, month precision only | Parse with `%b-%Y` |
| `zip_code` | Masked to three digits, `"190xx"`; 956 values | Keep the 3-digit prefix |
| `desc` | 98,660 values contain `<br>`, 117,217 start with a "Borrower added on …" stamp, 253 are whitespace only | Strip markup if used |
| Multi-line fields | `desc` contains embedded newlines | Use a CSV reader that allows newlines inside quotes |

Numeric columns are otherwise clean: no stray text and no padded whitespace.

### 7.2 Income and DTI

- **Zero income:** 1,667 rows with `annual_inc == 0`, all joint applications, almost all 2017–2018.
- **Implausible income:** 733 rows between $1 and $5,000; 583 above $1M; 93 above $5M. The maximum is $110M for an "Engineer" and the second is $61M for a "Waitress", both flagged as verified. 553 of the 583 incomes above $1M carry a verified status, so verification does not protect you.
- **Self-reported rounding:** 84% of incomes are multiples of $1,000 and 50% multiples of $5,000.
- **Outlier damage:** Pearson correlation with the target is 0.20, Spearman is 0.47. Use log, rank or winsorised income.
- **DTI sentinels:** 2 rows at -1, 135 rows at 999, 2,561 above 100, 13,739 above 50. Every row above 50 is a joint application where `dti` is computed on the primary applicant alone.
- **DTI policy caps:** the maximum DTI was about 30 in 2007–2008, 25 in 2009–2010, 30 in 2011, 35 in 2012–2013 and 40 in 2014. The distribution is truncated differently by year, and from 2015 the maximum is the 999 sentinel.

### 7.3 Ratios and limits

| Check | Rows |
|---|---|
| `revol_util` > 100 (max 892) | 7,343 |
| `bc_util` > 100 (max 340) | 30,906 |
| `il_util` > 100 (max 1,000) | 61,573 |
| `all_util` > 100 | 16,814 |
| `revol_bal` > `total_rev_hi_lim` | 7,819 |
| `open_acc` > `total_acc` | 2 |
| `tot_hi_cred_lim` or `total_rev_hi_lim` top-coded at 9,999,999 | 17 |
| `mo_sin_old_*` at 999 | 3 |
| `total_rec_late_fee` < 0 (float noise) | 8 |

Utilisation above 100% is possible when a balance exceeds its limit, so cap rather than delete. `revol_util` matches `100 × revol_bal / total_rev_hi_lim` within one point in 92.9% of rows; the rest disagree.

### 7.4 Categorical and text

- **`emp_title`:** 512,694 distinct raw values, 395,401 after lower-casing and stripping punctuation, 290,087 of them used once. 196,246 values carry stray whitespace. "Registered Nurse", "RN", "Registered nurse", "registered nurse", "Rn" and "rn" are all separate values. The top 100 normalised titles cover 30% of loans and the top 1,000 cover 52%.
- **`title`:** free text until early 2014 (32,327 distinct values in 2013), then a 12-value dropdown that duplicates `purpose` in 98–100% of rows. Useful only as text for pre-2014 loans.
- **`home_ownership`:** `ANY` (996 rows, almost all 2016+), `OTHER` (182 rows, 2008–2012) and `NONE` (54 rows) are era-specific codes, not real categories.
- **`purpose`:** `educational` effectively disappears after 2010 and `wedding` after 2013. Debt consolidation grew from 34% of loans in 2007 to 61% in 2014 and fell to 52% in 2018.
- **`addr_state`:** Iowa has 14 loans in total. 0.15% of rows have a state that disagrees with the usual state for their zip prefix.
- **`loan_status`:** 2,749 loans from 2007–2010 are labelled "Does not meet the credit policy", yet `policy_code` is 1 for all of them. These terminal loans also still carry a `next_pymnt_d`.

### 7.5 Policy truncation in the features

Because only accepted loans appear, feature ranges reflect underwriting rules that changed over time:

- **FICO floor:** minimum 610 in 2007, 635 in 2008, 660 from 2009. Scores are 5-point buckets; `fico_range_high` is always `fico_range_low + 4` (+5 at the top bucket).
- **Inquiries:** maximum `inq_last_6mths` fell from 33 in 2008 to 8 in 2011 and 5 from 2016.
- **Loan-to-income:** median 0.195, 99th percentile 0.50. Only 0.77% of loans exceed half of annual income.

### 7.6 Low-information columns

More than 97% a single value: `pymnt_plan` (99.97% "n"), `num_tl_120dpd_2m` (99.94% zero), `num_tl_30dpd` (99.73%), `delinq_amnt` (99.68%), `acc_now_delinq` (99.61%), `chargeoff_within_12_mths` (99.24%), `collections_12_mths_ex_med` (98.34%), `tax_liens` (97.14%).

### 7.7 Duplicates and repeat borrowers

`id` is unique and there is one pair of exact duplicates on a 12-field fingerprint. Because `member_id` is empty, repeat borrowers cannot be linked. As a rough indicator, 2.2% of rows share an identical earliest credit line, zip prefix, state, job title, income and home ownership with another loan. Random cross-validation can place the same person on both sides of a split.

---

## 8. Patterns

### 8.1 What moves the target

| Driver | Evidence |
|---|---|
| Income | Mean loan rises from $7,388 in the bottom income decile to $23,668 in the top. Spearman 0.50 using joint income where present |
| Term | 36 months: mean $12,746. 60 months: mean $20,738 |
| Existing revolving debt | `revol_bal` 0.46, `total_rev_hi_lim` 0.42, `total_bc_limit` 0.40, `max_bal_bc` 0.40 (Spearman) |
| Purpose | Small business $16,443, debt consolidation $15,967, credit card $15,320, car $9,394, moving $8,391, vacation $6,358 |
| Application type | Joint $19,632 against individual $14,788. Joint share grew from 0.1% in 2015 to 13.9% in 2018 |
| Home ownership | Mortgage $16,693, own $14,371, rent $13,196 |
| Job title | Physicians, managing directors and senior VPs average about $24k; cashiers, tellers and baristas about $8–9k |

**Purpose changes which feature matters.** For credit-card refinancing the loan tracks the revolving balance: the median loan is 0.98× `revol_bal`, the Spearman correlation is 0.61, and 27% of loans are within 15% of the balance. For home improvement and major purchases that correlation falls to 0.17 and 0.11, and income dominates.

**What barely matters.** FICO (Spearman 0.12), `dti` (0.06), state (explains 0.3% of variance), zip prefix (1.1%), and the delinquency, public-record, inquiry and recent-account counts (|ρ| mostly under 0.05, none above 0.09).

### 8.2 Redundant column groups

Keep one from each group (Pearson on 2016+ rows):

- `fico_range_low` / `fico_range_high` (1.00)
- `open_acc` / `num_sats` (0.999; identical in 94% of rows)
- `num_actv_rev_tl` / `num_rev_tl_bal_gt_0` (0.98)
- `tot_cur_bal` / `tot_hi_cred_lim` (0.97)
- `total_bal_il` / `total_il_high_credit_limit` / `total_bal_ex_mort` (0.88–0.95)
- `revol_util` / `bc_util` (0.88)
- `mths_since_recent_bc_dlq` / `mths_since_recent_revol_delinq` / `mths_since_last_delinq` (0.86–0.89)
- `open_rv_24m` / `acc_open_past_24mths` (0.85)
- `purpose` / `title` after 2014

### 8.3 Time

- **Feature drift:** median income rose from $50k (2007) to $75k (2018); median `dti` from 10 to about 18; median `revol_util` fell from 61 (2012) to 42 (2018); the verified share fell from 73% (2015) to 60% (2018).
- **Volume:** grew every year. The single largest month is March 2016 (61,992 loans), the month the $40k cap arrived.
- **Seasonality:** mild. October carries 10.1% of annual volume and February 6.8% (2013–2018).

---

## 9. Derived features worth building

Spearman correlation with `loan_amnt` on 2016+ rows in brackets.

| Feature | Definition | Why |
|---|---|---|
| Combined income (0.50) | `annual_inc_joint` if present, else `annual_inc` | Fixes zero incomes on joint loans; the strongest single feature |
| Log income | `log1p` of combined income | Tames the $110M tail for linear models |
| Combined DTI | `dti_joint` if present, else `dti`; set -1 and 999 to missing | Removes sentinels and the joint distortion |
| Policy cap | 25,000 / 35,000 / 40,000 by `issue_d` | Encodes the censoring point |
| Cap room (0.47) | min(policy cap, 0.5 × combined income) | Captures the cap and the loan-to-income ceiling together |
| Free monthly cash (0.47) | income / 12 × (1 − DTI / 100) | Affordability |
| Monthly debt payment (0.43) | DTI × income / 1200 | Existing obligations in dollars |
| Bankcard balance (0.41) | `total_bc_limit − bc_open_to_buy` | Debt available to refinance |
| Non-mortgage, non-installment debt (0.44) | `total_bal_ex_mort − total_bal_il` | Same idea, wider |
| Mortgage balance (0.22) | `tot_cur_bal − total_bal_ex_mort` | Homeowner scale |
| Credit history length (0.16) | `issue_d − earliest_cr_line` in years | Replaces a raw date |
| Purpose × revolving balance | Interaction, or separate models by purpose | The balance matters for refinancing only |
| No-employer flag | `emp_length` is null | Informative missingness |
| "Never" flags | One per `mths_since_*` column | Separates "never" from "long ago" |
| Vintage block flags | Pre-2012-08, pre-2015-12, pre-2017-03 | Marks structurally absent columns |
| Normalised job title | Lower-case, strip, collapse; then target-encode or bucket | Cuts 512k values to a usable set |
| Issue month index | Months since start | Captures drift; do not use `id` |
| Zip prefix | First three digits as a category or target encoding | Weak, but finer than state |
| Second-applicant history | `issue_d − sec_app_earliest_cr_line` | Joint loans only |

Fit any target encoding inside the training fold only.

---

## 10. Recommended preparation

1. Drop the 33 rows with a non-numeric `id`; sort by `issue_d`.
2. Drop the 3 mechanical copies, the 39 post-origination columns and the 4 ID or constant columns.
3. Decide the prediction moment, then keep or drop `term` and the 6 LendingClub outputs accordingly.
4. Choose a time window. 2016+ (1.37M rows) has every primary-applicant column, and a single $40k cap from March 2016. Using earlier years needs the vintage flags and the policy cap feature.
5. Parse `term`, `emp_length` and the date columns.
6. Build combined income and combined DTI; null out DTI of -1 and 999.
7. Winsorise or log income and the balance columns; cap utilisation ratios.
8. Encode structural nulls explicitly; do not mean-impute.
9. Collapse rare `home_ownership` levels; normalise `emp_title`.
10. Remove one column from each redundant group for linear models.
11. Validate with a forward-in-time split. Report MAE alongside R², and check errors by loan-size band.

---

## 11. Open questions and follow-ups

1. **Prediction moment.** Is `term` known before the amount in your use case? It moves R² from 0.39 to 0.47.
2. **Selection.** This file contains only funded loans. A model trained on it describes accepted borrowers, not applicants. The rejected-applications file sits in the same archive folder if you need the wider population.
3. **Loss function.** Given the heaping at round values and the hard cap, compare plain regression against quantile regression, a censored (Tobit-style) model, or ordinal classification over amount bands.
4. **Segment models.** Test separate models for refinancing purposes against the rest, and for joint against individual loans.
5. **Job-title signal.** Titles carry income-like information that the baseline only partly used (top 200 titles). A proper text or target encoding is the most likely source of further lift.
6. **Stability.** Re-run the baseline with train ≤ 2016 and test on 2017 and on 2018 separately to measure how fast performance decays.
