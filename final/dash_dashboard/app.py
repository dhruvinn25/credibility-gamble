"""Loan risk explorer (Plotly Dash): the final model's results on the 155,256 held-back test loans.

Run from the repo root after notebooks/10_final_model.ipynb has written final/outputs/:
    python final/dash_dashboard/app.py        then open http://127.0.0.1:8050
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html

OUT = Path(__file__).resolve().parents[1] / "outputs"
DATA = pd.read_parquet(OUT / "test_predictions.parquet")
RESULTS = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
IMPORTANCE = pd.read_csv(OUT / "feature_importance.csv").head(12)

COST_MISSED = RESULTS["costs"]["missed_default"]
COST_REJECTED = RESULTS["costs"]["rejected_good"]
DEFAULT_CUTOFF = RESULTS["costs"]["frozen_cutoff"]

# Same colour meanings as the report figures.
CHARGED_OFF, REPAID, ACCENT, NEUTRAL = "#D55E00", "#0072B2", "#1B7F79", "#6E6E6E"
FONT = dict(family="Arial, sans-serif", size=13, color="#243447")
PURPOSES = sorted(DATA["purpose"].unique())
GRADES = sorted(DATA["grade"].unique())


def base_layout(fig, title, height=330):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=15)), height=height, font=FONT,
                      margin=dict(l=60, r=20, t=50, b=50), paper_bgcolor="white", plot_bgcolor="white",
                      showlegend=False)
    fig.update_xaxes(gridcolor="#E6EBEF", zeroline=False)
    fig.update_yaxes(gridcolor="#E6EBEF", zeroline=False)
    return fig


def filtered(purposes, term, grades):
    view = DATA
    if purposes:
        view = view[view["purpose"].isin(purposes)]
    if term != "all":
        view = view[view["term"] == int(term)]
    if grades:
        view = view[view["grade"].isin(grades)]
    return view


def policy_counts(scores, outcome, cutoff):
    reject = scores >= cutoff
    return {"caught": int((reject & outcome).sum()), "rejected_good": int((reject & ~outcome).sum()),
            "missed": int((~reject & outcome).sum()), "approved_good": int((~reject & ~outcome).sum())}


def loss_curve(scores, outcome):
    """Expected loss per application at every cut-off, computed from sorted scores."""
    cutoffs = np.round(np.arange(0.05, 0.951, 0.01), 2)
    bad, good = np.sort(scores[outcome]), np.sort(scores[~outcome])
    missed = np.searchsorted(bad, cutoffs, side="left")                 # defaults scored below the cut-off
    rejected_good = len(good) - np.searchsorted(good, cutoffs, side="left")
    return cutoffs, (missed * COST_MISSED + rejected_good * COST_REJECTED) / max(len(scores), 1)


def card(label, value_id, note_id=None):
    return html.Div([
        html.Div(label, className="card-label"),
        html.Div(id=value_id, className="card-value"),
        html.Div(id=note_id, className="card-note") if note_id else None,
    ], className="card")


app = Dash(__name__, title="Loan risk explorer")
app.index_string = app.index_string.replace("</head>", """<style>
body {font-family: Arial, sans-serif; color:#243447; margin:0; background:#F6F8FA;}
.page {max-width:1280px; margin:0 auto; padding:18px 22px;}
h1 {font-size:22px; margin:0 0 2px;} .sub {color:#526171; font-size:13px; margin-bottom:14px;}
.controls {display:grid; grid-template-columns: 2fr 1.4fr 0.9fr 1fr; gap:16px; background:white; padding:12px 16px; border-radius:6px; margin-bottom:12px;}
.label {font-size:12px; font-weight:bold; margin-bottom:4px;}
.cards {display:grid; grid-template-columns: repeat(5, 1fr); gap:12px; margin-bottom:12px;}
.card {background:white; border-radius:6px; padding:10px 14px;}
.card-label {font-size:12px; color:#526171;} .card-value {font-size:24px; font-weight:bold; margin-top:2px;} .card-note {font-size:11.5px; color:#526171;}
.grid2 {display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin-bottom:12px;}
.panel {background:white; border-radius:6px; padding:6px 8px;}
.foot {font-size:11.5px; color:#526171; margin-top:6px;}
</style></head>""")

app.layout = html.Div(className="page", children=[
    html.H1("Loan risk explorer: who the model would reject, and what it costs"),
    html.Div(f"Final model (logistic regression on 52 application-time features) scored on "
             f"{len(DATA):,} held-back test loans, 2007–2016. Test AUC "
             f"{RESULTS['test_metrics']['B_no_pca']['test_AUC']:.3f} vs. LendingClub sub-grade "
             f"{RESULTS['test_metrics']['LC_sub_grade']['test_AUC']:.3f}.", className="sub"),
    html.Div(className="controls", children=[
        html.Div([html.Div("Reject when risk score is at least", className="label"),
                  dcc.Slider(id="cutoff", min=0.30, max=0.90, step=0.01, value=DEFAULT_CUTOFF,
                             marks={v: f"{v:.1f}" for v in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
                             tooltip={"placement": "bottom", "always_visible": True})]),
        html.Div([html.Div("Loan purpose", className="label"),
                  dcc.Dropdown(id="purpose", options=PURPOSES, multi=True, placeholder="All purposes")]),
        html.Div([html.Div("Term", className="label"),
                  dcc.RadioItems(id="term", options=[{"label": " All", "value": "all"}, {"label": " 36 mo", "value": "36"},
                                                     {"label": " 60 mo", "value": "60"}], value="all", inline=True)]),
        html.Div([html.Div("LendingClub grade", className="label"),
                  dcc.Dropdown(id="grade", options=GRADES, multi=True, placeholder="All grades")]),
    ]),
    html.Div(className="cards", children=[
        card("Loans in view", "k-loans", "k-rate"),
        card("Rejected by the model", "k-rejected", "k-rejected-note"),
        card("Defaults caught", "k-recall", "k-recall-note"),
        card("Expected loss / application", "k-loss", "k-loss-note"),
        card("Saving vs. approving everyone", "k-saving", "k-saving-note"),
    ]),
    html.Div(className="grid2", children=[
        html.Div(dcc.Graph(id="g-cost", config={"displaylogo": False}), className="panel"),
        html.Div(dcc.Graph(id="g-outcomes", config={"displaylogo": False}), className="panel"),
    ]),
    html.Div(className="grid2", children=[
        html.Div(dcc.Graph(id="g-deciles", config={"displaylogo": False}), className="panel"),
        html.Div([
            dcc.RadioItems(id="map-metric", inline=True, value="rejected",
                           options=[{"label": " Share the model rejects", "value": "rejected"},
                                    {"label": " Actual charge-off rate", "value": "actual"}],
                           style={"fontSize": "12px", "padding": "6px 8px 0"}),
            dcc.Graph(id="g-map", config={"displaylogo": False}),
        ], className="panel"),
    ]),
    html.Div(className="grid2", children=[
        html.Div(dcc.Graph(id="g-importance", config={"displaylogo": False}), className="panel"),
        html.Div([
            html.Div("Highest-risk loans in view, with the model's top three reasons", className="label",
                     style={"padding": "10px 8px 6px", "fontSize": "15px"}),
            dash_table.DataTable(id="t-risky", page_size=9, style_table={"overflowX": "auto"},
                                 style_cell={"fontFamily": "Arial", "fontSize": 12, "padding": "5px", "textAlign": "left"},
                                 style_header={"fontWeight": "bold", "backgroundColor": "#F0F4F7"},
                                 style_data_conditional=[{"if": {"filter_query": "{Outcome} = 'Charged off'", "column_id": "Outcome"},
                                                          "color": CHARGED_OFF, "fontWeight": "bold"}]),
        ], className="panel"),
    ]),
    html.Div(f"Costs are the team's estimates: ${COST_MISSED:,.0f} per approved loan that is charged off, "
             f"${COST_REJECTED:,.0f} per rejected loan that would have been repaid. Scores rank risk; they are not "
             "probabilities (balanced class weights). Test loans were never used to choose the model or the cut-off.",
             className="foot"),
])


@app.callback(
    [Output(i, "children") for i in ["k-loans", "k-rate", "k-rejected", "k-rejected-note", "k-recall", "k-recall-note",
                                      "k-loss", "k-loss-note", "k-saving", "k-saving-note"]]
    + [Output("g-cost", "figure"), Output("g-outcomes", "figure"), Output("g-deciles", "figure"),
       Output("g-map", "figure"), Output("g-importance", "figure"), Output("t-risky", "data"), Output("t-risky", "columns")],
    [Input("cutoff", "value"), Input("purpose", "value"), Input("term", "value"), Input("grade", "value"),
     Input("map-metric", "value")],
)
def update(cutoff, purposes, term, grades, map_metric):
    view = filtered(purposes, term, grades)
    n = len(view)
    if n == 0:
        empty = base_layout(go.Figure(), "No loans match these filters")
        return ["0", "", "–", "", "–", "", "–", "", "–", ""] + [empty] * 5 + [[], []]
    scores, outcome = view["risk_score"].to_numpy(), view["charged_off"].to_numpy().astype(bool)
    c = policy_counts(scores, outcome, cutoff)
    loss = (c["missed"] * COST_MISSED + c["rejected_good"] * COST_REJECTED) / n
    approve_all = outcome.mean() * COST_MISSED
    saving = approve_all - loss
    recall = c["caught"] / max(outcome.sum(), 1)

    kpis = [f"{n:,}", f"{outcome.mean():.1%} actually charged off",
            f"{(c['caught'] + c['rejected_good']) / n:.1%}", f"{c['caught'] + c['rejected_good']:,} loans",
            f"{recall:.1%}", f"{c['caught']:,} of {int(outcome.sum()):,} defaults",
            f"${loss:,.0f}", f"approve everyone: ${approve_all:,.0f}",
            f"{'+' if saving >= 0 else '−'}${abs(saving):,.0f}", "per application" if saving >= 0 else "per application: worse than approving everyone"]

    cutoffs, losses = loss_curve(scores, outcome)
    cost = go.Figure(go.Scatter(x=cutoffs, y=losses, mode="lines", line=dict(color=ACCENT, width=3),
                                hovertemplate="cut-off %{x:.2f}<br>$%{y:,.0f} per application<extra></extra>"))
    cost.add_hline(y=approve_all, line=dict(color=NEUTRAL, dash="dash"),
                   annotation_text=f"approve everyone ${approve_all:,.0f}", annotation_position="top left")
    cost.add_trace(go.Scatter(x=[cutoff], y=[loss], mode="markers", marker=dict(color=CHARGED_OFF, size=12),
                              hovertemplate="current cut-off<br>$%{y:,.0f}<extra></extra>"))
    base_layout(cost, "Expected loss per application by cut-off")
    cost.update_xaxes(title="Cut-off"); cost.update_yaxes(title="$ per application", rangemode="tozero")

    per = {k: 1000 * v / n for k, v in c.items()}
    labels = ["Approved, repaid", "Approved, charged off", "Rejected, would have repaid", "Rejected, would have defaulted"]
    values = [per["approved_good"], per["missed"], per["rejected_good"], per["caught"]]
    outcomes = go.Figure(go.Bar(y=labels, x=values, orientation="h", text=[f"{v:.0f}" for v in values],
                                textposition="outside", marker_color=[REPAID, CHARGED_OFF, "#9CB9D6", "#E8A57D"],
                                hovertemplate="%{y}: %{x:.1f} per 1,000<extra></extra>"))
    base_layout(outcomes, f"What cut-off {cutoff:.2f} does to every 1,000 applicants")
    outcomes.update_xaxes(range=[0, 1050], title="Applicants per 1,000"); outcomes.update_yaxes(autorange="reversed")

    dec = view.groupby("risk_decile")["charged_off"].agg(["mean", "size"]).reindex(range(1, 11))
    deciles = go.Figure(go.Bar(x=dec.index, y=100 * dec["mean"], text=[f"{100 * v:.0f}%" if v == v else "" for v in dec["mean"]],
                               textposition="outside", marker_color=[REPAID] * 2 + ["#BBBBBB"] * 6 + [CHARGED_OFF] * 2,
                               customdata=dec["size"], hovertemplate="decile %{x}<br>%{y:.1f}% charged off<br>%{customdata:,} loans<extra></extra>"))
    deciles.add_hline(y=100 * outcome.mean(), line=dict(color=NEUTRAL, dash="dash"))
    base_layout(deciles, "Charge-off rate by model risk decile (1 = safest)")
    deciles.update_xaxes(title="Risk decile (fixed on all test loans)", dtick=1)
    deciles.update_yaxes(title="Charged off (%)", rangemode="tozero")

    by_state = view.assign(rejected=scores >= cutoff).groupby("addr_state").agg(
        rejected=("rejected", "mean"), actual=("charged_off", "mean"), loans=("charged_off", "size")).reset_index()
    by_state = by_state[by_state["loans"] >= 30]
    value = 100 * by_state[map_metric]
    title = "Share of loans the model rejects, by state" if map_metric == "rejected" else "Actual charge-off rate, by state"
    usmap = go.Figure(go.Choropleth(locations=by_state["addr_state"], locationmode="USA-states", z=value,
                                    colorscale="Oranges", colorbar=dict(title="%", thickness=12),
                                    customdata=np.stack([100 * by_state["actual"], 100 * by_state["rejected"], by_state["loans"]], axis=1),
                                    hovertemplate="%{location}<br>model rejects %{customdata[1]:.1f}%<br>"
                                                  "actually charged off %{customdata[0]:.1f}%<br>%{customdata[2]:,} loans<extra></extra>"))
    usmap.update_geos(scope="usa", bgcolor="white")
    base_layout(usmap, title + " (states with 30+ loans)", height=300)
    usmap.update_layout(margin=dict(l=0, r=0, t=40, b=0))

    imp = IMPORTANCE.iloc[::-1]
    importance = go.Figure(go.Bar(y=imp["label"], x=100 * imp["auc_drop"], orientation="h", marker_color=ACCENT,
                                  hovertemplate="%{y}<br>AUC drop ×100: %{x:.2f}<extra></extra>"))
    base_layout(importance, "What the model relies on (permutation importance)", height=360)
    importance.update_xaxes(title="Drop in test AUC when shuffled (×100)")

    risky = view.nlargest(50, "risk_score")
    table = pd.DataFrame({
        "Score": risky["risk_score"].round(2), "Grade": risky["sub_grade"], "Purpose": risky["purpose"].str.replace("_", " "),
        "Amount": risky["loan_amnt"].map("${:,.0f}".format), "FICO": risky["fico_avg"].round(0).astype(int),
        "Reasons": risky["top_reason_1"] + "; " + risky["top_reason_2"] + "; " + risky["top_reason_3"],
        "Outcome": np.where(risky["charged_off"] == 1, "Charged off", "Repaid"),
    })
    columns = [{"name": col, "id": col} for col in table.columns]
    return kpis + [cost, outcomes, deciles, usmap, importance, table.to_dict("records"), columns]


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
