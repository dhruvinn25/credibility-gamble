# Credibility Gamble

DATA 230 (Data Intelligence and Visualization) group project, Fall 2026.

**Question.** Which borrower and loan characteristics known at application time separate loans that are charged off from loans that are repaid, and does that information go beyond LendingClub's own grade?

## Data

LendingClub accepted loans, 2007 to 2018 Q4: 2,260,668 loans and 151 columns in one 1.6 GB CSV (`accepted_2007_to_2018Q4.csv`). The file is not stored in this repo.

To reproduce, download the file and tell the code where it is, in one of three ways:

1. set the `LC_RAW_CSV` environment variable to its full path, or
2. create `local_config.json` in the repo root containing `{"raw_csv": "<full path>"}`, or
3. place it at `data/raw/accepted_2007_to_2018Q4.csv`.

## Setup

```bash
conda env create -f environment.yml
```

```bash
conda activate credibility-gamble
```

## Layout

| Path | Contents |
|---|---|
| `notebooks/01_cleaning.ipynb` | Raw CSV to cleaned and modelling datasets, with the cleaning figures |
| `notebooks/02_eda.ipynb` | Exploratory analysis and the EDA figures |
| `notebooks/03_gpu_eda.ipynb` | CPU against GPU (RAPIDS) timing comparison |
| `src/` | Shared code: paths, cleaning, derived features, plot style |
| `figures/` | Figures written by the notebooks |
| `tableau/` | Dashboard workbook; its data extract is rebuilt by the cleaning notebook |
| `docs/PROJECT_LOG.md` | Running documentation: decisions, findings, challenges, Q&A notes |
| `docs/loan_data_profile.md` | Initial profile of the raw file |
| `data/` | Processed files, not committed |

Run the notebooks in order. Each one runs top to bottom from the raw CSV.

## Team and AI use

Members, roles and the generative-AI disclosure are recorded in `docs/PROJECT_LOG.md`.
