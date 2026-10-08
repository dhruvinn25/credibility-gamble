"""Profiling helpers that work on the all-text raw table, one column at a time."""
import numpy as np
import pandas as pd

from . import columns

# Missingness patterns, in the order they are drawn.
ALWAYS = "Collected in every year"
ADDED_2012 = "Credit-bureau detail added during 2012"
ADDED_2015 = "Credit-bureau detail added Dec 2015"
EVENT = "Event fields: empty = never happened, or no longer collected"
JOINT = "Joint applications only (from Oct 2015)"
AFTER = "After-issue events: hardship, settlement, next payment"
NEVER = "Never filled"
BLOCK_ORDER = [ALWAYS, ADDED_2012, ADDED_2015, EVENT, JOINT, AFTER, NEVER]


def null_profile(loans, year: np.ndarray):
    """Null rate per column overall and per issue year, plus the null count per row.

    `loans` is an ingest.RawLoans; columns are read one at a time to keep memory flat.
    """
    years = np.arange(year.min(), year.max() + 1)
    position = year - years[0]
    loans_per_year = np.bincount(position, minlength=len(years))
    per_row = np.zeros(loans.num_rows, dtype=np.int16)
    overall, by_year = {}, {}
    for name in loans.names:
        is_null = loans.col(name).is_null().to_numpy()
        per_row += is_null
        overall[name] = is_null.mean()
        by_year[name] = np.bincount(position, weights=is_null, minlength=len(years)) / loans_per_year
    by_year = pd.DataFrame(by_year, index=pd.Index(years, name="issue_year")).T
    return pd.Series(overall, name="null_rate"), by_year, per_row, pd.Series(loans_per_year, index=years)


def missing_blocks(overall: pd.Series, by_year: pd.DataFrame, loans_per_year: pd.Series) -> pd.DataFrame:
    """Label each column with the pattern its missing values follow across issue years."""
    rows = []
    for col in overall.index:
        rates = by_year.loc[col]
        populated = rates.index[rates < 0.5]
        first_year = int(populated[0]) if len(populated) else None
        if first_year is None:
            later = np.nan
        else:
            since = rates.index >= first_year
            later = float(np.average(rates[since], weights=loans_per_year[since]))
        rate = overall[col]
        if rate > 0.9999:
            block = NEVER
        elif "joint" in col or col.startswith("sec_app"):
            block = JOINT
        elif columns.FAMILY_OF[col] == "Recorded after issue" and rate > 0.5:
            block = AFTER
        elif first_year is not None and first_year <= 2008 and rate < 0.10:
            block = ALWAYS
        elif first_year in (2012, 2013) and later < 0.20:
            block = ADDED_2012
        elif first_year is not None and first_year >= 2015 and later < 0.50:
            block = ADDED_2015
        else:
            block = EVENT
        rows.append({"column": col, "block": block, "first_year": first_year, "null_rate": rate, "null_rate_since": later})
    out = pd.DataFrame(rows).set_index("column")
    out["block"] = pd.Categorical(out["block"], categories=BLOCK_ORDER, ordered=True)
    return out.sort_values(["block", "first_year", "null_rate"], na_position="last")
