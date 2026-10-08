# Project log

Running documentation for the DATA 230 group project. Updated at the end of every step; slides and Q&A answers are drawn from here.

- **Last updated:** 2026-10-08, end of step 1 (dataset introduction and motivation)
- **Next step:** step 2, cleaning and processing

**Status of numbers.** `P` = provisional: taken from the initial profile (`docs/loan_data_profile.md`) or a quick baseline, not yet reproduced by project code. `V` = verified: produced by a named notebook cell. Only `V` numbers go on a slide.

---

## 0. Requirement checklist (Part A, mid-presentation, 40 pts)

| # | Requirement | Pts | Status |
|---|---|---|---|
| 1 | Dataset described, tied to the goal, shown to be complex | 5 | Drafted (section 2, figure 1) |
| 2 | Cleaning steps with rationale, visuals that illustrate cleaning, challenges | 5 | Not started |
| 3 | ≥6 meaningful EDA visuals tied to the question, insights and decisions, ML direction justified by EDA, GPU-accelerated EDA explained | 10 | Not started |
| 4 | One interactive Tableau dashboard, built and presented by one member | 10 | Not started |
| 5 | Presentation: 15 min, findings not code, last slide shows each member's contribution | 5 | Not started |
| 6 | Q&A: 5 min | 5 | Not started |

Course rules that apply throughout:

- EDA figures must come from committed code; charts inside the dashboard do not count toward the figure total.
- Project-management-tool evidence (this repo's history) must appear in the presentation.
- Generative-AI use must be disclosed, and every AI-produced number verified.
- All code, figures and writing must be original; cite the dataset and any references.
- Tableau work is submitted as `.twbx` and reopened to check that it works.

## 1. Goal, audience, roles

**Goal.** We want to find out which borrower and loan characteristics known at application time separate charged-off loans from repaid ones, so that a lender or investor can decide which loans to fund and whether to trust LendingClub's grade on its own.

**Audience for the analysis and dashboard.** A credit risk analyst or an investor choosing loans on the platform.

**What a good Part A looks like.**

- A cleaned, documented dataset that a teammate could model from without asking questions.
- Six to eight figures, each answering a stated question and driving a stated decision.
- A decision table in the form `Column / issue | Decision | Because`.
- An ML direction where every choice points back to an EDA finding.
- One Tableau dashboard that answers the audience's questions in a few clicks.

**Team.**

| Member | GitHub | Owns |
|---|---|---|
| Dhruvin | dhruvinn25 | To be decided |
| Diljot Singh | to be added | To be decided |
| Jabez Williams | to be added | To be decided |

**Open items.**

- Who builds and presents the Tableau dashboard. That member cannot present a dashboard in the final, and Tableau cannot be reused.
- GitHub usernames for Diljot and Jabez.

Settled: the dataset is claimed on the Canvas discussion, and the presentation date leaves enough time for the full plan.

## 2. Dataset card and motivation

All numbers in this section are `V`: produced by `notebooks/01_cleaning.ipynb`, section 1, and saved in `docs/numbers/01_structure.json`.

### Dataset card

| Item | Value | Notebook section |
|---|---|---|
| Name | LendingClub accepted loans, 2007 to 2018 Q4 | |
| Source | Kaggle: N. George, *All Lending Club loan data*, https://www.kaggle.com/datasets/wordsforthewise/lending-club (file `accepted_2007_to_2018Q4.csv`). Originally published by LendingClub on its own site. | |
| Licence | CC0, public domain (as stated on the Kaggle page, checked 2026-10-08) | |
| Size | 1.675 GB CSV; 2,260,701 rows × 151 columns | 1.1 |
| Loans | 2,260,668, after removing 33 summary lines that are not loans | 1.2 |
| Grain | One row per funded loan; `id` is unique; `member_id` is empty | 1.3 |
| Period | Issued June 2007 to December 2018: 139 months, none missing; 95.8% of loans are from 2013 or later | 1.4 |
| Outcome | `loan_status`: 1,076,751 fully paid, 268,559 charged off, 878,317 current, 34,292 late, in grace or in default, 2,749 older "does not meet the credit policy" loans | 1.7 |
| Known outcome | 59.5% of loans are fully paid or charged off; of those, 20.0% were charged off | 1.7 |

The uploader notes one change to the original files: percent signs were removed from `int_rate` and `revol_util`.

### What the 151 columns are

Each column has one role, set in `src/columns.py` by asking whether it was known when the loan was issued.

| Family | Columns | Examples | Usable to predict default? |
|---|---|---|---|
| Borrower-stated | 12 | `annual_inc`, `emp_title`, `home_ownership`, `purpose` | Yes |
| Credit bureau, primary applicant | 70 | `fico_range_low`, `dti`, `revol_util`, `open_acc` | Yes |
| Credit bureau, second applicant | 14 | `dti_joint`, `sec_app_fico_range_low` | Yes, joint loans only |
| Loan amount and its copies | 4 | `loan_amnt`, `funded_amnt`, `installment` | Yes |
| Set at issue | 8 | `int_rate`, `grade`, `sub_grade`, `term`, `verification_status` | Yes, but it is LendingClub's own risk view; report with and without |
| Recorded after issue | 39 | `loan_status`, `total_pymnt`, `recoveries`, `last_fico_range_high`, hardship and settlement fields | No. `loan_status` supplies the label |
| ID or constant | 4 | `id`, `member_id`, `url`, `policy_code` | No |

108 columns were known at issue.

### Key columns

Meanings paraphrased from LendingClub's data dictionary.

| Column | Meaning |
|---|---|
| `loan_status` | Current state of the loan: fully paid, charged off, current, late, and so on |
| `issue_d` | Month the loan was funded |
| `loan_amnt` | Amount the borrower applied for |
| `term` | Number of monthly payments: 36 or 60 |
| `int_rate` | Interest rate on the loan, in percent |
| `grade`, `sub_grade` | LendingClub's risk grade, A to G, and sub-grade, A1 to G5 |
| `annual_inc` | Self-reported annual income |
| `emp_title`, `emp_length` | Job title as typed by the borrower; years in current job, capped at 10+ |
| `home_ownership` | Rent, own, or mortgage |
| `purpose` | Category the borrower chose for the loan |
| `dti` | Monthly debt payments, excluding mortgage and this loan, divided by monthly income |
| `fico_range_low`, `fico_range_high` | Range the borrower's FICO score fell in at origination |
| `revol_bal`, `revol_util` | Revolving credit balance, and that balance as a share of the revolving limit |
| `earliest_cr_line` | Month the borrower's first credit line was opened |
| `application_type` | Individual or joint application |
| `addr_state`, `zip_code` | State, and the first three digits of the zip code |

### Why this dataset

- **A real decision with real outcomes.** Each row is a loan that someone funded, with what happened to it afterwards. The question, which loans go bad, is the one a lender or investor on the platform actually faces.
- **A built-in benchmark.** LendingClub graded every loan before issue. That lets us ask a sharper question than "can we predict default": does the borrower's own data say anything the grade does not?
- **It supports both halves of the project.** There is enough breadth for descriptive analysis (who borrows, for what, where, when) and a clear target for prediction.
- **It is public and large.** CC0 licence, 2.26 million rows and 151 columns, against a course minimum of 50,000 rows and 20 features.

### Why it is complex

| Kind of difficulty | Evidence | Notebook section |
|---|---|---|
| Size | 1.675 GB; the full table as text does not fit in the memory free on a 16 GB laptop, so it is read one column at a time | 1.1, 1.2 |
| Rows that are not data | 33 summary lines mixed in with the loans | 1.2 |
| Not in date order | The first row is from December 2015; any time split must sort first | 1.4 |
| Numbers and dates stored as text | `term` (" 36 months"), `emp_length` ("10+ years"), and 11 month-year date columns; in a 100,000-row sample pandas reads 36 columns as text and `describe()` reports only 115 | 1.5 |
| A third of the columns are off limits | 39 columns were recorded after issue and would give the outcome away | 1.6 |
| Outcome not yet known | About 40% of loans had not finished when the data was captured (59.5% are fully paid or charged off) | 1.7 |
| Missing data | 57 columns are more than 30% missing; the average loan has 48 empty cells out of 151 | 1.8 |
| Missing for different reasons | 34 columns only start during 2012 and 14 in December 2015; 6 are empty because the event never happened or the field was retired; 16 exist only for joint applications; 21 record rare after-issue events | 1.8, figure 1 |
| Placeholders that are not marked missing | `dti` is 999 in 135 rows and negative in 2; `annual_inc` is 0 in 1,667 rows, all of them joint applications | 1.9 |
| Extreme values | 583 incomes above $1 million; the largest is $110 million | 1.9 |
| Free text | `emp_title` has 512,694 distinct values, still 411,810 after ignoring case and stray spaces; 196,246 entries have stray spaces | 1.9 |

**Figure 1** (`figures/cleaning/fig01_application_detail_over_time.png`). *How much is known about a loan at application, depending on when it was issued?* Of the 108 application-time columns, the average loan has 39 filled before 2012, 73 from September 2012, and 88 from 2016.

- **Insight:** a 2018 loan carries more than twice the detail of a 2010 loan. Missing data follows the calendar, not chance: whole blocks of columns did not exist before 2012 or the end of 2015.
- **Decision:** no blanket "drop anything over 30% missing" rule and no mean imputation. Each pattern gets its own treatment in step 2, and the modelling period must be chosen with these steps in mind.
## 3. Cleaning log

Filled in during step 2. One row per cleaning step.

| Step | What we did | Why | Before → after | Figure | Notebook cell |
|---|---|---|---|---|---|

## 4. EDA findings

Filled in during step 3. One row per figure kept.

| Figure | Question it answers | Insight | Decision it drives | Notebook cell |
|---|---|---|---|---|

## 5. Decision table

Filled in during steps 2 and 3. Proposed entries from the initial profile, to be confirmed in the notebooks:

| Column / issue | Proposed decision | Because | Status |
|---|---|---|---|
| 33 rows with text in `id` | Drop the rows | Summary lines left in by the export; every other cell is empty | V (01, 1.2) |
| `member_id`, `url`, `policy_code` | Drop the columns | Empty, a copy of `id`, and a constant | P |
| 39 columns recorded after issue | Drop the columns | Unknown at application time; they reveal the outcome | P |
| `term`, `emp_length`, 11 date columns | Parse to numbers and dates | Stored as text, so `describe()` skips them | P |
| `dti` = -1 or 999 | Treat as missing | Impossible values, not real ratios | P |
| `annual_inc` = 0 on joint loans | Use `annual_inc_joint` | The primary applicant has no income of their own | P |
| Columns that start in 2012, 2015 or 2017 | Keep, add a "collected yet" flag, do not impute | Null means not collected in that year | P |
| `mths_since_*` nulls | Keep as "never", add a flag | Null means the event never happened | P |
| `emp_title` and `emp_length` both null | Keep as its own category | These borrowers differ in income and loan size | P |
| Loans without a final outcome | Exclude from modelling | 39% are still current; recent finished loans over-represent early failures | P |

## 6. ML direction

Provisional; finalised in step 5.

- **Task:** binary classification, charged off against fully paid.
- **Benchmark:** LendingClub's sub-grade.
- **Why not loan amount (the first idea):** `funded_amnt` and `installment` reveal it almost exactly, and without them an untuned model reached only R² 0.39–0.47 (P).
- **Feasibility check:** an untuned model on 36-month loans, trained on 2012–2014 and tested on 2015, reached AUC 0.70 against 0.68 for sub-grade alone (P).

## 7. Dashboard

Filled in during step 6: design brief, wireframe, build notes, and the insights the dashboard surfaces.

## 8. Challenges

| Challenge | How we handled it |
|---|---|
| The raw file is 1.6 GB and 151 columns wide; loading it whole as text crashed the notebook kernel | Convert once to Parquet and read one column at a time (`src/ingest.py`) |
| A fresh conda environment crashed on the first plot when run without activating it | Always activate the environment (or put its `Library\bin` on PATH) before running notebooks |
| The first target (loan amount) turned out to be leaked by other columns | Measured the leak, then changed the question to default risk |
| Many loans have no outcome yet | Restrict to loans old enough to have finished (rule to be set in step 2) |

## 9. Q&A bank

| Likely question | Short answer |
|---|---|
| Why did you not predict loan amount? | It is the borrower's own choice, so honest features explain under half the variance, and the columns that do predict it only exist after the amount is set. |
| Why drop so many columns? | 39 of them describe what happened after the loan was issued. Using them would be predicting the past from the future. |
| Why not use all 2.26M loans? | 39% have no final outcome. Among recent loans, the finished ones are mostly early failures, which would inflate the default rate. |
| Is LendingClub's grade a fair feature? | It is known at issue, so it is not a leak. It is also LendingClub's own risk model, so we report results with and without it. |

## 10. AI-use log and contributions

**Generative-AI disclosure.**

| Date | Tool | Used for |
|---|---|---|
| 2026-10-08 | Claude Code (Anthropic) | Profiling the raw file; two quick feasibility baselines; reading the lecture slides for project requirements; drafting the project plan, repo scaffolding and this log |
| 2026-10-08 | Claude Code (Anthropic) | Step 1: wrote `src/ingest.py`, `src/columns.py`, `src/profile.py`, `src/plotstyle.py` and section 1 of `notebooks/01_cleaning.ipynb`; drafted section 2 of this log from the notebook's output |

All AI-produced numbers are marked `P` until a team member has reproduced them from a committed notebook. Prompts are available on request.

**Member contributions.** Taken from the repo history at presentation time.

| Member | Contributions |
|---|---|
