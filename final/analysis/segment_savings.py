"""Where does the model save the most money? Grid over every combination of the Dash dashboard's filters.

Segments: every combination of term (36 / 60 / all) x purpose (14 / all) x grade (A-G / all).
For each segment, on the 155,256 held-back test loans (conservative model):
  1. saving per application and in total at the dashboard's frozen cut-off 0.70, against approving everyone;
  2. a segment-specific cut-off chosen on the 621,020 development loans' out-of-fold scores (never on test),
     then applied to the test loans.
Saving = cost of approving everyone − cost of the model's decisions, with the grid search's costs
($4,977.14 per approved loan that is charged off, $2,296.85 per rejected loan that would have been repaid).

Run from the repo root:  python final/analysis/segment_savings.py
Writes final/outputs/segment_savings.csv and final/outputs/segment_savings_summary.md
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "final" / "outputs"
OOF = ROOT / "final" / "teammate_classification" / "classification_oof_scores" / "run_20261127T030506Z" / "oof_scores.parquet"
CLEAN = Path(json.loads((ROOT / "local_config.json").read_text(encoding="utf-8-sig"))["clean_parquet"])

RESULTS = json.loads((OUT / "results_final.json").read_text(encoding="utf-8"))
C_MISS, C_REJ = RESULTS["costs"]["missed_default"], RESULTS["costs"]["rejected_good"]
FROZEN = RESULTS["costs"]["frozen_cutoff"]
CUTOFFS = np.round(np.arange(0.05, 0.951, 0.01), 2)  # 0.05 = reject almost everyone, 0.95 = approve almost everyone
MIN_TEST = 300   # smallest segment (test loans) we report
MIN_DEV = 1000   # smallest segment (development loans) we tune a cut-off on

test = pd.read_parquet(OUT / "test_predictions_final.parquet", columns=["model_dataset_position", "charged_off", "risk_score", "grade", "purpose", "term"])
oof = pd.read_parquet(OOF, columns=["model_dataset_position", "charged_off", "conservative_score"])
seg_cols = pd.read_parquet(CLEAN, columns=["grade", "purpose", "term"])
dev = oof.join(seg_cols, on="model_dataset_position")  # the loader only drops columns, so positions match the clean file
dev["term"] = dev["term"].astype(int)
assert len(dev) == 621_020 and dev["grade"].notna().all()


def cost_per_app(scores, bad, cutoffs):
    """Expected cost per application at each cut-off (reject when score >= cut-off)."""
    s_bad, s_good = np.sort(scores[bad]), np.sort(scores[~bad])
    missed = np.searchsorted(s_bad, cutoffs, side="left")
    rejected_good = len(s_good) - np.searchsorted(s_good, cutoffs, side="left")
    return (missed * C_MISS + rejected_good * C_REJ) / len(scores)


def mask(frame, term, purpose, grade):
    m = np.ones(len(frame), dtype=bool)
    if term != "All":
        m &= frame["term"].to_numpy() == term
    if purpose != "All":
        m &= frame["purpose"].to_numpy() == purpose
    if grade != "All":
        m &= frame["grade"].to_numpy() == grade
    return m


rows = []
terms = ["All", 36, 60]
purposes = ["All"] + sorted(test["purpose"].unique())
grades = ["All"] + list("ABCDEFG")
t_s, t_y = test["risk_score"].to_numpy(), test["charged_off"].to_numpy().astype(bool)
d_s, d_y = dev["conservative_score"].to_numpy(), dev["charged_off"].to_numpy().astype(bool)
for term, purpose, grade in itertools.product(terms, purposes, grades):
    tm = mask(test, term, purpose, grade)
    n = int(tm.sum())
    if n < MIN_TEST:
        continue
    s, y = t_s[tm], t_y[tm]
    approve_all = y.mean() * C_MISS
    frozen_cost = cost_per_app(s, y, np.array([FROZEN]))[0]
    dm = mask(dev, term, purpose, grade)
    tuned = np.nan
    if dm.sum() >= MIN_DEV:
        dev_costs = cost_per_app(d_s[dm], d_y[dm], CUTOFFS)
        tuned = float(CUTOFFS[int(np.argmin(dev_costs))])
    tuned_cost = cost_per_app(s, y, np.array([tuned]))[0] if not np.isnan(tuned) else np.nan
    rows.append({
        "term": term, "purpose": purpose, "grade": grade,
        "level": sum(v != "All" for v in (term, purpose, grade)),
        "test_loans": n, "default_rate": y.mean(), "rejected_at_0.70": (s >= FROZEN).mean(),
        "approve_all_cost_per_app": approve_all,
        "saving_per_app_0.70": approve_all - frozen_cost, "saving_total_0.70": (approve_all - frozen_cost) * n,
        "tuned_cutoff_dev": tuned, "rejected_at_tuned": (s >= tuned).mean() if not np.isnan(tuned) else np.nan,
        "saving_per_app_tuned": approve_all - tuned_cost, "saving_total_tuned": (approve_all - tuned_cost) * n,
    })
res = pd.DataFrame(rows)
res.to_csv(OUT / "segment_savings.csv", index=False)

# --------------------------------------------------------------------------- summary
overall = res.query("level == 0").iloc[0]
seg_plan = None  # one tuned cut-off per term x purpose x grade cell (cells too small fall back to 0.70)
cells = test.groupby(["term", "purpose", "grade"]).size().rename("n").reset_index()
total_tuned = 0.0
for _, c in cells.iterrows():
    tm = mask(test, c["term"], c["purpose"], c["grade"])
    dm = mask(dev, c["term"], c["purpose"], c["grade"])
    cut = FROZEN
    if dm.sum() >= MIN_DEV:
        cut = float(CUTOFFS[int(np.argmin(cost_per_app(d_s[dm], d_y[dm], CUTOFFS)))])
    s, y = t_s[tm], t_y[tm]
    total_tuned += (y.mean() * C_MISS - cost_per_app(s, y, np.array([cut]))[0]) * tm.sum()


def fmt(df, cols):
    out = df[cols].copy()
    for c in out.columns:
        if c.startswith("saving_total"):
            out[c] = out[c].map(lambda v: f"${v / 1e6:,.2f}M")
        elif c.startswith("saving_per_app") or c.endswith("cost_per_app"):
            out[c] = out[c].map(lambda v: f"${v:,.0f}")
        elif c in ("default_rate",) or c.startswith("rejected"):
            out[c] = out[c].map(lambda v: f"{v:.1%}")
        elif c == "test_loans":
            out[c] = out[c].map(lambda v: f"{v:,}")
        elif c == "tuned_cutoff_dev":
            out[c] = out[c].map(lambda v: f"{v:.2f}")
    return out.to_markdown(index=False)


cols = ["term", "purpose", "grade", "test_loans", "default_rate", "rejected_at_0.70", "saving_per_app_0.70", "saving_total_0.70",
        "tuned_cutoff_dev", "saving_per_app_tuned", "saving_total_tuned"]
one_way = res.query("level == 1")
cells_rep = res.query("level == 3")
md = [f"# Segment savings (test set, {len(test):,} loans, conservative model)\n",
      f"Overall at cut-off {FROZEN}: saving ${overall['saving_per_app_0.70']:,.0f} per application, ${overall['saving_total_0.70'] / 1e6:,.2f}M in total.",
      f"One cut-off per term x purpose x grade cell (chosen on development loans): ${total_tuned / 1e6:,.2f}M in total.\n",
      "## One filter at a time\n", fmt(one_way.sort_values("saving_total_0.70", ascending=False), cols),
      "\n## Top 15 full combinations by total saving at 0.70\n", fmt(cells_rep.nlargest(15, "saving_total_0.70"), cols),
      "\n## Top 15 full combinations by saving per application (tuned cut-off)\n", fmt(cells_rep.nlargest(15, "saving_per_app_tuned"), cols),
      "\n## Combinations where 0.70 loses money against approving everyone\n", fmt(cells_rep[cells_rep["saving_per_app_0.70"] < 0].nsmallest(15, "saving_total_0.70"), cols)]
(OUT / "segment_savings_summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
