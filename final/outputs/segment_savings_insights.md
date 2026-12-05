# Where does the model save money? Insight for the ML section

**Setup.** The Dash dashboard's model (the conservative model, cut-off 0.70) on the 155,256 held-back test loans. Every combination of its filters was checked: term (36 / 60 months) × loan purpose (14) × LendingClub grade (A–G), plus each filter on its own. *Saving* = what approving everyone would cost minus what the model's decisions cost, at $4,977 per approved loan that is charged off and $2,297 per rejected loan that would have been repaid. Segments with fewer than 300 test loans are not reported.

## Insight table

| Segment | Test loans | Share of loans | Charge-off rate | Saving at cut-off 0.70 | Share of total saving |
|---|---:|---:|---:|---:|---:|
| **All test loans** | 155,256 | 100% | 15.2% | **$2.51M** ($16 per applicant) | 100% |
| Grades E, F, G | 10,339 | 6.7% | 31–42% | **$2.66M** | 106% |
| Grade D | 20,102 | 12.9% | 24.4% | $0.65M | 26% |
| Grades A, B, C | 124,815 | 80.4% | 5.5–18.7% | **−$0.80M** (loses money) | −32% |
| 60-month loans | 13,570 | 8.7% | 25.0% | $1.31M | 52% |
| 36-month loans | 141,686 | 91.3% | 14.2% | $1.19M | 48% |
| Debt consolidation | 88,887 | 57% | 16.0% | $2.01M | 80% |
| **Best single combination:** 60-month · debt consolidation · grade F | 827 | 0.5% | 38.8% | $0.56M (**$677 per applicant**) | 22% |
| Top 4 combinations (debt consolidation: 60-month F and E; 36-month E and D) | 15,511 | 10% | 25–39% | $1.99M | 79% |

**Better rule: one cut-off per grade.** Each grade's cut-off was chosen on the 621,020 development loans, never on the test set:

| Grade | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Cut-off | 0.82 | 0.79 | 0.75 | 0.72 | 0.66 | 0.66 | 0.61 |

On the test loans this saves **$3.29M instead of $2.51M (+31%)**. Almost all of the gain comes from no longer losing money on grades A–C (−$0.80M becomes −$0.02M).

## Paragraph for the slide / script

> Almost all of the model's savings come from a small, high-risk slice of applicants. Grades E to G are only 7% of loans, yet they produce $2.66 million of savings on the test set, more than the $2.51 million total. That is possible because the model *loses* $0.80 million on grades A to C, where the defaults it catches don't make up for the good borrowers it turns away. Sixty-month loans are 9% of applicants but 52% of the savings. The best single combination is a 60-month, grade-F debt-consolidation loan: the model saves $677 per application there. The four best combinations cover 10% of loans and 79% of the savings. The fix is simple: instead of one cut-off for everyone, be stricter as the grade gets riskier (0.82 for grade A down to 0.61 for grade G). That raises the test-set saving from $2.51 million to $3.29 million, 31% more, with every cut-off chosen on the training data, not the test set.

## Caveats (for Q&A)

- The costs are the team's per-loan estimates (assumptions), not LendingClub's profit figures.
- The model itself never sees grade. Grade is used only to *set the cut-off*, which a lender can do because grade is known at decision time.
- Small combinations (a few hundred loans) are noisy, so trust the grade and term level results more than any single cell.
- "Saving" is relative to approving everyone in that segment, on test loans from the same period (2007–2016 issues); it is not a forecast.

Source: `final/analysis/segment_savings.py` → full grid in `final/outputs/segment_savings.csv`, tables in `final/outputs/segment_savings_summary.md`.
