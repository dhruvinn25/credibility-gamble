# Project log

Running documentation for the DATA 230 group project. Updated at the end of every step; slides and Q&A answers are drawn from here.

- **Last updated:** 2026-10-08, end of step 0 (setup and framing)
- **Next step:** step 1, dataset introduction and motivation

**Status of numbers.** `P` = provisional: taken from the initial profile (`docs/loan_data_profile.md`) or a quick baseline, not yet reproduced by project code. `V` = verified: produced by a named notebook cell. Only `V` numbers go on a slide.

---

## 0. Requirement checklist (Part A, mid-presentation, 40 pts)

| # | Requirement | Pts | Status |
|---|---|---|---|
| 1 | Dataset described, tied to the goal, shown to be complex | 5 | Not started |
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
| To be filled in | | |
| To be filled in | | |

**Open items.**

- Presentation date (later than the 10/09 in the Lecture 7 slides).
- Who builds and presents the Tableau dashboard. That member cannot present a dashboard in the final, and Tableau cannot be reused.
- Confirm the dataset is claimed on the Canvas discussion.
- Confirm the exact download link for the citation.

## 2. Dataset card and motivation

| Item | Value | Status |
|---|---|---|
| Name | LendingClub accepted loans, 2007 to 2018 Q4 | |
| Source | LendingClub public loan statistics; file `accepted_2007_to_2018Q4.csv` (download link to be confirmed) | |
| Size | 1.675 GB CSV; 2,260,701 rows, of which 2,260,668 are loans; 151 columns | P |
| Grain | One row per funded loan; `id` is unique | P |
| Period | Issued June 2007 to December 2018, 139 months with no gaps; snapshot taken about March 2019 | P |
| Column families | 12 borrower-stated, 70 credit-bureau, 14 joint-applicant, 8 set by LendingClub or chosen with the loan, 39 recorded after issue, 4 IDs or constants, plus `loan_amnt`, `funded_amnt`, `funded_amnt_inv`, `installment` | P |
| Outcome | `loan_status`: 1,076,751 fully paid, 268,559 charged off, 878,317 still current, the rest late or in grace | P |

**Why this dataset.** To be written in step 1.

**Why it is complex.** To be written in step 1, with numbers and one figure.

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
| 33 rows with text in `id` | Drop the rows | Summary lines left in by the export; every other cell is empty | P |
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
| The raw file is 1.6 GB and 151 columns wide | Convert once to Parquet; load only the columns each analysis needs |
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

All AI-produced numbers are marked `P` until a team member has reproduced them from a committed notebook. Prompts are available on request.

**Member contributions.** Taken from the repo history at presentation time.

| Member | Contributions |
|---|---|
