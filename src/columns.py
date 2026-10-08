"""The role of each of the 151 raw columns, judged against one question:
was this known when the loan was issued?
"""

ID_OR_CONSTANT = ["id", "member_id", "url", "policy_code"]

# What the borrower told LendingClub, plus the issue month.
BORROWER_STATED = [
    "annual_inc", "annual_inc_joint", "emp_title", "emp_length", "home_ownership", "purpose",
    "title", "desc", "zip_code", "addr_state", "application_type", "issue_d",
]

# The amount asked for and its mechanical copies.
LOAN_AMOUNT = ["loan_amnt", "funded_amnt", "funded_amnt_inv", "installment"]

# Set by LendingClub's underwriting, or chosen by the borrower together with the amount.
SET_AT_ISSUE = [
    "int_rate", "grade", "sub_grade", "verification_status", "verification_status_joint",
    "initial_list_status", "term", "disbursement_method",
]

# Credit-bureau snapshot of the primary applicant at application time.
CREDIT_BUREAU = [
    "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low", "fico_range_high", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "collections_12_mths_ex_med", "mths_since_last_major_derog", "acc_now_delinq",
    "tot_coll_amt", "tot_cur_bal", "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m",
    "mths_since_rcnt_il", "total_bal_il", "il_util", "open_rv_12m", "open_rv_24m", "max_bal_bc", "all_util",
    "total_rev_hi_lim", "inq_fi", "total_cu_tl", "inq_last_12m", "acc_open_past_24mths", "avg_cur_bal",
    "bc_open_to_buy", "bc_util", "chargeoff_within_12_mths", "delinq_amnt", "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl", "mort_acc", "mths_since_recent_bc",
    "mths_since_recent_bc_dlq", "mths_since_recent_inq", "mths_since_recent_revol_delinq",
    "num_accts_ever_120_pd", "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl",
    "num_op_rev_tl", "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats", "num_tl_120dpd_2m", "num_tl_30dpd",
    "num_tl_90g_dpd_24m", "num_tl_op_past_12m", "pct_tl_nvr_dlq", "percent_bc_gt_75", "pub_rec_bankruptcies",
    "tax_liens", "tot_hi_cred_lim", "total_bal_ex_mort", "total_bc_limit", "total_il_high_credit_limit",
]

# Credit-bureau snapshot of the second applicant on joint loans.
JOINT_APPLICANT = [
    "dti_joint", "revol_bal_joint", "sec_app_fico_range_low", "sec_app_fico_range_high",
    "sec_app_earliest_cr_line", "sec_app_inq_last_6mths", "sec_app_mort_acc", "sec_app_open_acc",
    "sec_app_revol_util", "sec_app_open_act_il", "sec_app_num_rev_accts",
    "sec_app_chargeoff_within_12_mths", "sec_app_collections_12_mths_ex_med",
    "sec_app_mths_since_last_major_derog",
]

# Recorded after the loan was issued: repayment, collections, hardship plans, settlements.
# `loan_status` is in this group; it is the source of the outcome label, never a feature.
AFTER_ISSUE = [
    "loan_status", "pymnt_plan", "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d", "last_fico_range_high",
    "last_fico_range_low", "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
    "deferral_term", "hardship_amount", "hardship_start_date", "hardship_end_date",
    "payment_plan_start_date", "hardship_length", "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest", "hardship_payoff_balance_amount",
    "hardship_last_payment_amount", "debt_settlement_flag", "debt_settlement_flag_date",
    "settlement_status", "settlement_date", "settlement_amount", "settlement_percentage", "settlement_term",
]

FAMILIES = {
    "Borrower-stated": BORROWER_STATED,
    "Credit bureau (primary applicant)": CREDIT_BUREAU,
    "Credit bureau (second applicant)": JOINT_APPLICANT,
    "Loan amount and its copies": LOAN_AMOUNT,
    "Set at issue (pricing, term, verification)": SET_AT_ISSUE,
    "Recorded after issue": AFTER_ISSUE,
    "ID or constant": ID_OR_CONSTANT,
}

FAMILY_OF = {column: family for family, members in FAMILIES.items() for column in members}

KNOWN_AT_ISSUE = BORROWER_STATED + CREDIT_BUREAU + JOINT_APPLICANT + LOAN_AMOUNT + SET_AT_ISSUE


def check_complete(raw_columns: list[str]) -> None:
    """Every raw column must have exactly one role."""
    assigned = [c for members in FAMILIES.values() for c in members]
    if len(assigned) != len(set(assigned)):
        raise ValueError("a column is assigned to more than one family")
    missing, extra = set(raw_columns) - set(assigned), set(assigned) - set(raw_columns)
    if missing or extra:
        raise ValueError(f"unassigned columns: {sorted(missing)}; unknown columns: {sorted(extra)}")
