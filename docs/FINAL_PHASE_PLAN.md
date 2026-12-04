# Final phase: status review and plan

Written 2026-12-04 after reviewing `LendingClub_Classification_Handoff_NoData.zip` and `DATA230_Final_Presentation_Requirements.pdf`. Numbers marked *(checked)* were recomputed from the files in the handoff; everything else is quoted from the handoff's own notes.

---

## 1. Deadline

Both the requirements PDF and the Lecture 13 slides in the handoff say:

- **Final presentation: 12/04, in class.** 20 minutes plus 5 minutes of Q&A, hard stop at 20.
- **Due on Canvas 12/04 at 11:59 pm:** slides, technical report, code, "everything else". The GitHub link must be in the slides and must work.
- Final exam 12/11 (concepts only; includes hand-calculating PCA and ROC).

12/04 is today. If your section really presents today, use the **same-day plan in section 6**. If your group's date is later, as your mid-presentation was, use the full plan in section 5.

## 2. What the handoff contains

| Item | What it is | State |
|---|---|---|
| `ML/load_clean_data.ipynb` | Drops 23 agreed columns from `loans_clean.parquet` and saves `loans_model.parquet`: 776,276 rows, 52 predictors plus `charged_off` | Ran on your teammate's machine. **Cannot run here: its input is not in the zip** |
| `ML/grid_search_gpu.ipynb` | Colab GPU (cuML) grid search: logistic regression, 180 settings × 5 folds, 19 cut-offs, chosen by expected dollar loss | Ran on a T4 on 26 Nov |
| `ML/grid_search_results.csv` | 3,420 rows of cross-validated results | Present |
| `ML/classification_oof_scores/.../oof_scores.parquet` | Held-out (out-of-fold) scores for 621,020 development loans under 3 shortlisted settings | Present; ran on 27 Nov |
| `ML/streamlit_dashboard/app.py` | One Streamlit dashboard: three cut-off policies as stacked bars, a metrics table, a cost chart with a default-rate slider | Present; reads only the grid CSV |
| `docs/DATA230_Lecture13...pdf` | Requirements and rubric (same as your PDF, plus the report rubric) | Reference |

The README says these exist elsewhere but were deliberately left out: the EDA notebook (`lending_club_1st_draft.ipynb`), the step that builds `loans_clean.parquet` from the raw CSV, a grade-comparison analysis, an affordability experiment, a forecasting workflow and an exploratory logistic-regression notebook.

### The model, as built

- **Target:** `charged_off` (1 = charged off, 0 = fully paid). Default rate in the development rows: 15.15% *(checked)*.
- **Features:** 52 application-time columns. LendingClub's grade, sub-grade, interest rate and installment are deliberately excluded, as are issue date, zip code and `loan_status`.
- **Split:** random stratified 80/20. 621,020 development rows go into 5 folds; 155,256 holdout rows are **reserved and never evaluated**.
- **Pipeline:** one-hot categoricals; log10 income; standardise numerics; PCA on numerics keeping 99% of variance; cuML logistic regression.
- **Results:**
  - AUC ranges only 0.677 to 0.689 across all 180 settings *(checked)*.
  - The best setting has AUC 0.689 and average precision 0.273.
  - Pooled out-of-fold AUC is 0.6887 *(checked)*.

## 3. Problems found in the review

Each of these is either a Q&A risk or a rubric gap.

1. **Resolved: the loader's input was found and the output matches byte for byte.**
   - The input is `C:\Users\dhruv\OneDrive\Desktop\lending-club\loans_clean.parquet` (776,276 rows × 76 columns, saved 10/9 by the Part A EDA notebook `lending_club_1st_draft.ipynb` in the same folder).
   - Running the loader on it gives 776,276 × 53 with SHA-256 `161cfeea…a35a2`, exactly the file the GPU runs used *(checked)*. The GPU notebooks can therefore be rerun exactly if ever needed.
   - The same folder holds the mid-presentation deck, the Tableau workbook (`midterm_workbook.twbx`, so the mid tool was Tableau), `tableau_loans.csv`, `decision_log.pdf` and `log.md`. Its git remote is `dhruvinn25/lending-club-eda`.
   - An older folder, `Documents\Projects\credibility-gamble-claude`, has a 10/7 loan-amount-era `loans_clean.parquet` (2.26M × 90). It is **not** the right input: the loader fails on it.2. **The "three lending models" are one model at three cut-offs.**
   - All three are L2 logistic regression with balanced class weights and PCA 0.99.
   - Their scores correlate at 0.998 to 0.99995, and their AUCs are 0.6884 to 0.6887 *(checked)*. Only the cut-off differs (0.70, 0.60, 0.40).
   - The dashboard title "How Each Lending Model Classifies Borrowers" will invite a hard question. Relabel them as three approval policies built on one model.
3. **Hyperparameter tuning changed almost nothing.** The whole grid sits within about 0.01 AUC. That is a finding to state ("performance is limited by the information in the data, not by tuning"), not a result to dwell on.
4. **The money case is thin, and two of the three dashboard policies lose to doing nothing.**
   - Under the grid's own cost assumptions, approving every loan costs about $754 per application. The best setting costs $736, about 2.4% better *(checked)*.
   - The dashboard's three policies cost $739, $804 and $1,295 under those same assumptions *(checked)*, so "middle" and "high recall" are worse than approving everyone.
   - Under the dashboard's own 2.5:1 assumption at a 15% default rate, my arithmetic from the saved rates gives about $827 (conservative), $868 (middle) and $1,314 (high recall) per application, against about $861 for approving everyone.
   - The dashboard never shows the approve-everyone baseline. This must be fixed and explained, not hidden.
5. **There is no feature importance or explainability yet, and the rubric requires both** for full ML marks in the presentation and the report.
   - PCA makes the logistic coefficients describe components, not features, so they cannot be read directly.
   - The saved scores alone cannot explain anything; that needs the feature data (see problem 1).
6. **The holdout was never used.** The reported numbers are cross-validation numbers on data that also chose the settings. One final evaluation on the 155,256 reserved rows is needed for honest headline numbers.
7. **No benchmark against LendingClub's grade.** That is the most interesting result available.
   - My earlier quick baseline (36-month loans, 2012–2014 train, 2015 test) gave: borrower data only, AUC 0.687; sub-grade alone, 0.679; both together, 0.70.
   - The team's 0.689 is consistent with that.
   - The README mentions a grade-comparison analysis that was left out of the zip. Ask for it.
8. **Design limits to acknowledge (Q&A and report).**
   - **Random split:** loans from 2008 and 2018 are mixed, so the result does not show performance on future loans.
   - **Imputation before the split:** missing values were filled on the full dataset before splitting (the README says so).
   - **Scores are not probabilities:** balanced weights push the average score to 0.46 against a true rate of 0.15 *(checked)*.
   - **The cohort:** the 776,276 rows are fully paid or charged-off loans issued June 2007 to March 2016: 708,368 on 36-month terms and 67,908 on 60-month terms *(checked)*. That looks like a "loan has had time to finish" rule, which avoids the early-default bias. Confirm the exact rule in `lending_club_1st_draft.ipynb` so it can be stated precisely.
9. **GPU-vs-CPU EDA comparison is missing.** The report rubric's full marks for Processing & EDA (15 pts) need RAPIDS EDA explicitly compared with CPU EDA. GPU model training does not count. Check whether the team did this for the mid.
10. **Only one final dashboard exists; two are required.** They must use two different course tools, neither the mid tool, and be presented by the two members who did not present the mid dashboard. Each must show ML results.
11. **Environment on this laptop.**
    - Windows Application Control now blocks a pandas DLL in the `credibility-gamble` conda environment. It worked in October. The Anaconda base environment still works.
    - `python` is not on PATH here, so the README's `python -m venv` commands will fail as written.
    - Both are fixable, but budget time.
12. **Two repos have diverged.**
    - This folder (`credibility-gamble-new`, branch `part-a`, never pushed) only reached Part A step 1.
    - The team's real work lives elsewhere, including the GitHub remote, which I have not read.
    - Decide which repo is submitted, because its link goes on the slides.

## 4. Gap analysis against the rubrics

### Final presentation (50 pts) plus submission (20 pts)

| Criterion | Pts | Have | Missing |
|---|---|---|---|
| Dataset & problem complexity | 10 | Large, messy dataset; clear problem | A 2-minute recap slide set (dataset, cleaning, the question) |
| ML results & insights | 15 | One model, CV metrics, one loss-vs-cut-off chart | ≥6 strong ML visuals; feature importance; explainability; holdout result; grade benchmark; insight tied to the goal |
| Dashboard design | 15 | One Streamlit app (good start) | Second dashboard in another tool; fix "three models" labels; add the approve-all baseline; more interactivity tied to ML |
| Storytelling & delivery | 5 | Nothing | A narrative: data → insight → decision |
| Q&A | 5 | Nothing | Prepared answers to the risks in section 3 |
| Submission | 20 | Partial | Slides, both dashboards' code, working GitHub link |

### Technical report (60 pts)

| Criterion | Pts | Missing |
|---|---|---|
| Dataset & problem complexity | 10 | Written section (most material exists in `docs/PROJECT_LOG.md` and the team's EDA) |
| Processing & EDA | 15 | Before/after cleaning visuals, ≥6 EDA visuals with insights, **RAPIDS GPU vs CPU EDA comparison**, link from EDA to ML choices |
| ML results & explainability | 15 | ≥6 ML visuals including performance, feature importance and explainability; metrics; strengths and limits |
| Dashboard design & integration | 10 | Screenshots and write-up of all 3 dashboards (mid Tableau plus the two final ones) |
| Report quality | 10 | IEEE template, 250-word abstract, references, AI-use acknowledgement, appendix with collaborative-writing evidence |

## 5. Full plan (if you have more than a day)

Rough effort is shown per phase. ★ marks rubric-critical items.

### Phase 0: unblock (½ day; mostly messages to the team)

- 0.1 Confirm the presentation date and slot.
- 0.2 Confirm roles.
  - Who presented the mid dashboard, and in which tool (presumably Tableau)?
  - Which two members present the final dashboards, and in which two tools? Streamlit plus one of Power BI or Plotly Dash.
- 0.3 Ask your teammate for the grade-comparison analysis. (The cleaned data, the EDA notebook, the mid slides and the Tableau workbook are already on this laptop in `OneDrive\Desktop\lending-club`.)
- 0.4 Decide the submission repo. Then bring the handoff code, its saved results (not the data) and this plan into it, so the commit history shows each member's work.
- 0.5 Fix the Python environment: rebuild the conda env, or use a venv from Anaconda base, and confirm pandas imports. Install `streamlit` and `plotly` for the dashboard.

### Phase 1: reproduce what exists (½ day)

- 1.1 Run `load_clean_data.ipynb`.
  - Confirm 776,276 rows, 53 columns and a 15.15% charge-off rate.
  - Compare the SHA-256 with `161cfeea…`. A mismatch only matters for byte-exact reruns, not for new analysis.
- 1.2 Run the Streamlit dashboard locally from the bundled CSV and confirm it renders.
- 1.3 Record in `PROJECT_LOG.md` what was reproduced and what was taken on trust.

### Phase 2: final model and honest evaluation (1 day) ★

The data is 621k × ~120 encoded columns, so a CPU fit takes minutes. No GPU is needed.

- 2.1 **Freeze** the chosen configuration and cut-off before looking at the holdout. Recommendation: the cost-based choice, with the cut-off taken from the development OOF scores.
- 2.2 **Refit** on all 621,020 development rows. **Evaluate once** on the 155,256 holdout rows: AUC, average precision, recall, precision, specificity and dollar loss at the cut-off, all against the approve-everyone baseline.
- 2.3 **Explainable version:** fit the same logistic regression without PCA.
  - If its AUC matches (expected, since 99% variance is kept), use its standardised coefficients and odds ratios as feature importance.
  - Add permutation importance on the original features as a model-agnostic check.
- 2.4 **Explainability:**
  - SHAP for linear models: a summary plot, plus a waterfall for one approved and one rejected borrower.
  - Partial-dependence curves for the top 3 features.
- 2.5 **Benchmark against LendingClub:** on the same holdout, compare three rankings: sub-grade alone, our model, and our model plus sub-grade and interest rate. This answers the project question directly. It needs `grade`/`sub_grade`, which are in `loans_clean.parquet` but not `loans_model.parquet`.
- 2.6 *(Should.)* One non-linear comparison model (histogram gradient boosting, CPU) to show whether the 0.69 ceiling is the data or the model. Keep it to one fit with modest tuning.
- 2.7 *(Should.)* A time check: train on earlier loans, test on later ones, and report the drop. Have it ready for the "random split" question.

### Phase 3: ML visuals, at least 6, each making one point at a glance ★

| # | Figure | Message | Needs features? |
|---|---|---|---|
| 1 | ROC curves: model vs LendingClub sub-grade vs combined (holdout) | Does borrower data beat or add to the grade? | Yes (grade) |
| 2 | Expected loss per application vs cut-off, with approve-all and reject-all lines | Where the model saves money, and how little | No (OOF scores) |
| 3 | Charge-off rate by model score decile (lift) | The riskiest 10% default at X% vs 15% overall | No |
| 4 | Confusion matrix at the chosen cut-off, per 1,000 applicants | What the policy actually does to people | No |
| 5 | Feature importance: top 15 standardised coefficients (no-PCA model), or permutation importance | What drives risk | Yes |
| 6 | SHAP summary, plus one borrower's waterfall | Why this applicant was flagged | Yes |
| 7 | Calibration: mean score vs observed rate by decile | Scores rank well but are not probabilities | No |
| 8 | Precision–recall curve with the 15% base-rate line | Imbalance: what catching defaults costs in false alarms | No |
| 9 | Error by subgroup (term, purpose, issue year) | Where the model fails | Yes |
| 10 | PCA cumulative explained variance (links to Lecture 13) | Why 99% was kept, and that PCA adds nothing to accuracy | Yes |

Figures 2, 3, 4, 7 and 8 can be made **today from the saved OOF scores**, without the feature data. Final versions should use holdout scores from phase 2.

### Phase 4: two final dashboards, both showing ML results ★

- **Dashboard A, Streamlit** (exists; presenter = final presenter 1):
  - Relabel "three models" as "three approval policies (one model)".
  - Add the approve-everyone baseline to the cost chart.
  - Add a **cut-off slider driven by the OOF/holdout scores** that live-updates the confusion bars and dollar loss. Today the slider only changes a hypothetical default mix, which is weak interactivity.
  - Add a feature-importance tab.
  - Make sure every number on screen matches the slides.
- **Dashboard B, Power BI or Plotly Dash** (presenter = final presenter 2). Theme: *risk explorer*.
  - Data: holdout loans with model score, risk decile, actual outcome and key features (exported CSV).
  - Views: default rate by score decile; slicers for purpose, term, state and income band; a map of predicted vs actual default rate by state (a rate, not a count); a "what the policy rejects" table.
  - Power BI is quicker if that presenter knows it. Plotly Dash keeps everything in Python.
- Rehearse each demo to under 3 minutes, and keep screenshots as backup.

### Phase 5: presentation (20 minutes) ★

| Minutes | Slides | Content |
|---|---|---|
| 0–2 | 1–2 | Question and why it matters; dataset in one slide (2.26M loans × 151 columns → 776k × 52) |
| 2–4 | 3–4 | What EDA and cleaning changed: leakage removed, missing-by-design columns, imbalance |
| 4–12 | 5–10 | ML: setup, holdout result, benchmark vs grade, cost vs cut-off, feature importance, explainability, limits |
| 12–18 | 11–12 | Dashboard demos, about 3 minutes each, two presenters |
| 18–20 | 13–14 | Decisions and recommendations; limits; **last slide: member contributions and GitHub link** |

Build the Q&A bank from section 3. Every member should be able to answer it.

### Phase 6: technical report (IEEE format, 60 pts)

- Sections 1–4 (abstract, introduction, data and processing, EDA): reuse the team's EDA, this repo's dataset card and figure 1, and the before/after cleaning visuals.
- **GPU vs CPU EDA ★:** run the same EDA operations (load, group-bys, missing-value profile, correlations) in pandas and in RAPIDS `cudf.pandas` on the full 2.26M rows, and report the timings and what changed. Locally this is the RTX 5050 under WSL2, with Colab as fallback; or reuse the team's version if one exists.
- Section 5: ML methods, metrics and the ≥6 ML visuals from phase 3.
- Section 6: screenshots of all 3 dashboards and the decision each supports.
- Sections 7–9: conclusion, references (dataset CC0 citation, libraries), AI-use acknowledgement, appendix with screenshots of collaborative-writing version history.

### Phase 7: submission checklist

- [ ] Slides (PDF + PPTX) with the working GitHub link
- [ ] Report PDF (IEEE)
- [ ] Code: cleaning/EDA, loader, grid, OOF, final model, figures, both dashboards, requirements files
- [ ] Mid Tableau `.twbx`, reopened and checked
- [ ] Dashboard run instructions in the README
- [ ] AI-use disclosure in slides and report
- [ ] Repo history shows each member's commits

## 6. Same-day plan (if you present today)

Order matters; stop where time runs out.

1. **First hour:** confirm who presents the two final dashboards. The data is already on this laptop and verified.
2. **Now, from the saved scores, no data needed** (about 1–2 hours): figures 2, 3, 4, 7 and 8 from the OOF scores, and the dashboard fixes (relabel policies, add the approve-all baseline).
3. **As soon as the data arrives** (about 1–2 hours):
   - no-PCA refit;
   - coefficient importance (figure 5);
   - SHAP summary (figure 6);
   - one holdout evaluation;
   - the grade benchmark (figure 1) if `sub_grade` is available.
4. **Second dashboard:** the fastest route is Plotly Dash over the OOF scores (a cut-off slider driving the confusion matrix and cost, plus the decile view). About 1–2 hours.
5. **Slides** from the table in phase 5, then a rehearsal. About 2 hours.
6. **Report and GPU comparison:** whatever remains before 11:59 pm. Prioritise the ML section and dashboard screenshots; state any missing GPU comparison honestly rather than fake it.

## 7. Questions for the team

1. Is our presentation today? If not, when?
2. Who presented the mid dashboard, in which tool? Who presents the two final dashboards?
3. Can we get the grade-comparison analysis?
4. What exact rule selected the 776,276 finished loans (issued up to March 2016)?
5. Did anyone do a RAPIDS GPU vs CPU EDA comparison for the mid?
6. Which GitHub repo is the submission repo: `lending-club-eda` (Part A), `credibility-gamble`, or the one the classification work came from?
