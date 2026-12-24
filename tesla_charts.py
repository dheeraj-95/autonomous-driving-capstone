"""Plotly charts for the Tesla dashboard (Tab 2).

Notebook 07 shows this same code cell by cell; keeping it in one module is what
guarantees that the notebook and the app draw identical charts.
"""
# --- shared settings ---
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

GROUPS = ["Verified Autopilot", "Claimed, not verified", "No Autopilot claim"]
GROUP_COLORS = {"Verified Autopilot": "#C0392B", "Claimed, not verified": "#E67E22",
                "No Autopilot claim": "#7F8C8D"}   # same colour for a group in every chart
VICTIMS = {"tesla_driver": "Tesla driver", "tesla_occupant": "Tesla passenger",
           "other_vehicle": "Other vehicle", "cyclist_ped": "Cyclist or pedestrian",
           "not_recorded": "Not recorded"}
VICTIM_COLORS = {"Tesla driver": "#257de0", "Tesla passenger": "#f47230", "Other vehicle": "#00b894",
                 "Cyclist or pedestrian": "#f2a600", "Not recorded": "#c4c4c4"}
MODELS = ["S", "3", "X", "Y", "Unknown"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
BLUE, ORANGE = "#257de0", "#f47230"


def style(fig, title, x=None, y=None, height=380):
    """One look for every chart."""
    fig.update_layout(template="plotly_white", title=dict(text=title, font_size=16), height=height,
                      margin=dict(l=10, r=20, t=90, b=10), bargap=0.3, legend_title_text="",
                      legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0),
                      font=dict(color="#333333"), legend_traceorder="normal")
    fig.update_traces(selector=dict(type="bar"), insidetextanchor="middle")
    if fig.layout.barmode != "stack":                      # labels above the bars; stacked bars keep them inside
        fig.update_traces(selector=dict(type="bar"), textposition="outside", textangle=0, cliponaxis=False)
    fig.update_xaxes(title=x, automargin=True)
    fig.update_yaxes(title=y, automargin=True)
    return fig
# --- end shared settings ---


# ---------- When and where ----------
def fig_events_per_year(df):
    t = df.groupby("year").agg(Events=("deaths", "size"), Deaths=("deaths", "sum")).reset_index()
    fig = px.bar(t, x="year", y=["Events", "Deaths"], barmode="group", text_auto=True,
                 color_discrete_sequence=[BLUE, ORANGE])
    fig.update_xaxes(dtick=1)
    return style(fig, "Recorded fatal events rose from 2 in 2013 to 93 in 2022", "Year", "Count")


def fig_events_per_month(df):
    t = df.set_index("date").resample("MS").size().reset_index(name="events")
    fig = px.line(t, x="date", y="events", markers=True, color_discrete_sequence=[BLUE])
    fig.update_traces(line_width=2, marker_size=5)
    return style(fig, "Months without a recorded fatal event became rare after 2018", "Month", "Events per month")


def fig_events_per_weekday(df):
    t = df["weekday"].value_counts().reindex(WEEKDAYS, fill_value=0).reset_index()
    t.columns = ["weekday", "events"]
    fig = px.bar(t, x="weekday", y="events", text_auto=True, color_discrete_sequence=[BLUE])
    return style(fig, "Saturday and Sunday have the most fatal events", None, "Events")


def fig_heatmap(df, row, col, title, col_order=None, top=None):
    """Events for every row x column pair, busiest rows on top."""
    order = df[row].value_counts().index
    if top:
        order = order[:top]
    t = pd.crosstab(df[row], df[col]).reindex(order)
    if col_order:
        t = t.reindex(columns=col_order, fill_value=0)
    t.columns = [str(c) for c in t.columns]
    fig = px.imshow(t, text_auto=True, aspect="auto",
                    color_continuous_scale=["#f3f7fd", "#257de0", "#0b3a73"])
    fig.update_xaxes(type="category")
    fig = style(fig, title, None, None, height=140 + 24 * len(t))
    fig.update_layout(coloraxis_showscale=False)
    return fig


def fig_country(df):
    t = df["country"].value_counts().sort_values().reset_index()
    t.columns = ["country", "events"]
    fig = px.bar(t, x="events", y="country", orientation="h", text_auto=True,
                 color_discrete_sequence=[BLUE])
    share = (df["country"] == "USA").mean()
    return style(fig, f"{share:.0%} of recorded events happened in the USA", "Events", None, height=620)


def fig_state_map(df):
    t = df[df["country"] == "USA"]["state"].value_counts().reset_index()
    t.columns = ["state", "events"]
    fig = px.choropleth(t, locations="state", locationmode="USA-states", color="events", scope="usa",
                        color_continuous_scale=["#dce9fb", "#257de0", "#0b3a73"])
    top = t.iloc[0]
    fig = style(fig, f"{top['state']} alone has {top['events']} of the {t['events'].sum()} US events", height=460)
    fig.update_layout(coloraxis_colorbar=dict(title="Events", thickness=12))
    return fig


# ---------- The death events ----------
def fig_victims_per_event(df):
    t = df["deaths"].value_counts().sort_index().reset_index()
    t.columns = ["deaths", "events"]
    fig = px.bar(t, x="deaths", y="events", text_auto=True, color_discrete_sequence=[BLUE])
    fig.update_xaxes(dtick=1)
    return style(fig, f"{(df['deaths'] == 1).mean():.0%} of events killed one person",
                 "Deaths in the event", "Events")


def _per_year(df, flag, title):
    t = df[df[flag]].groupby("year").size().reindex(range(df["year"].min(), df["year"].max() + 1), fill_value=0)
    t = t.reset_index(name="events")
    fig = px.bar(t, x="year", y="events", text_auto=True, color_discrete_sequence=[BLUE])
    fig.update_xaxes(dtick=1)
    return style(fig, title, "Year", "Events")


def fig_driver_deaths(df):
    d = df.assign(driver_died=df["tesla_driver"] > 0)
    n = d["driver_died"].sum()
    return _per_year(d, "driver_died", f"A Tesla driver died in {n} events ({n / len(d):.0%})")


def fig_occupant_share(df):
    t = pd.Series({"Tesla occupant died": df["occupant_died"].sum(),
                   "No Tesla occupant death recorded": (~df["occupant_died"]).sum()})
    fig = go.Figure(go.Pie(labels=t.index, values=t.values, hole=0.65, sort=False, textinfo="value",
                           marker=dict(colors=[BLUE, "#d5d9de"], line=dict(color="white", width=2))))
    fig.add_annotation(text=f"<b>{df['occupant_died'].mean():.0%}</b>", showarrow=False, font_size=34)
    return style(fig, "In about half of events, a Tesla driver or passenger died")


def fig_vru(df):
    n = df["vru_died"].sum()
    return _per_year(df, "vru_died", f"{n} events ({n / len(df):.0%}) killed a cyclist or pedestrian")


def fig_other_vehicle(df):
    n = df["other_vehicle_died"].sum()
    return _per_year(df, "other_vehicle_died", f"{n} events ({n / len(df):.0%}) killed someone in another vehicle")


def fig_who_died(df):
    t = df[list(VICTIMS)].sum().rename(VICTIMS)
    fig = go.Figure()
    for name, n in t.items():
        fig.add_bar(y=["All events"], x=[n / t.sum() * 100], name=name, orientation="h",
                    text=f"{n / t.sum():.0%}", textposition="inside", textangle=0,
                    marker=dict(color=VICTIM_COLORS[name], line=dict(color="white", width=2)),
                    hovertemplate=f"{name}: {n} deaths<extra></extra>")
    fig.update_layout(barmode="stack")
    return style(fig, "Tesla occupants are 47% of the dead; people outside the Tesla are 50%",
                 "Share of all deaths (%)", None, height=260)


# ---------- Models and verified Autopilot deaths ----------
def fig_models(df):
    t = df.groupby("model").agg(Events=("deaths", "size"), Deaths=("deaths", "sum")).reindex(MODELS).reset_index()
    fig = px.bar(t, x="model", y=["Events", "Deaths"], barmode="group", text_auto=True,
                 color_discrete_sequence=[BLUE, ORANGE])
    fig.update_xaxes(type="category")
    return style(fig, f"The model is unknown in {(df['model'] == 'Unknown').mean():.0%} of events",
                 "Tesla model", "Count")


def fig_verified_per_year(df):
    t = df.groupby("year")[["verified_ap_deaths", "verified_plus_sgo_deaths"]].sum()
    fig = go.Figure()
    fig.add_bar(x=t.index, y=t["verified_ap_deaths"], name="Verified Autopilot deaths",
                marker_color=GROUP_COLORS["Verified Autopilot"], text=t["verified_ap_deaths"])
    fig.add_scatter(x=t.index, y=t["verified_plus_sgo_deaths"], mode="lines+markers",
                    name="Verified + reported to NHTSA (broader count)", line=dict(color="#333333", width=2),
                    marker_size=8)
    fig.update_xaxes(dtick=1)
    fig = style(fig, "Verified Autopilot deaths peaked in 2022, with 7", "Year", "Deaths")
    return fig.update_traces(selector=dict(type="bar"), textposition="inside", texttemplate="%{y:.0f}", insidetextanchor="start")


def fig_verified_by(df, col, title):
    t = df[df["verified_ap_deaths"] > 0].groupby(col)["verified_ap_deaths"].sum().sort_values().reset_index()
    fig = px.bar(t, x="verified_ap_deaths", y=col, orientation="h", text_auto=True,
                 color_discrete_sequence=[GROUP_COLORS["Verified Autopilot"]])
    fig.update_yaxes(type="category")
    return style(fig, title, "Verified Autopilot deaths", None, height=320)


def fig_funnel(df):
    auto = df["autopilot_group"] != "No Autopilot claim"
    t = pd.DataFrame({"stage": ["All fatal events", "Autopilot claimed or verified", "Autopilot verified"],
                      "events": [len(df), auto.sum(), (df["verified_ap_deaths"] > 0).sum()]})
    fig = px.funnel(t, x="events", y="stage", color_discrete_sequence=[GROUP_COLORS["Verified Autopilot"]])
    return style(fig, f"Of {len(df)} events, {t.events[1]} are linked to Autopilot and {t.events[2]} are verified")


# ---------- Central comparison: Autopilot vs non-Autopilot ----------
def comparison_table(df):
    t = df.groupby("autopilot_group").agg(
        Events=("deaths", "size"), Deaths=("deaths", "sum"), dpe=("deaths", "mean"),
        multi=("multi_fatality", "mean"), occ=("occupant_died", "mean"),
        vru=("vru_died", "mean"), other=("other_vehicle_died", "mean")).reindex(GROUPS)
    t[["multi", "occ", "vru", "other"]] = (t[["multi", "occ", "vru", "other"]] * 100).round(1)
    t["dpe"] = t["dpe"].round(2)
    t.index.name = "Group"
    return t.rename(columns={"dpe": "Deaths per event", "multi": "% multi-fatality", "occ": "% Tesla occupant died",
                             "vru": "% cyclist or pedestrian died", "other": "% other-vehicle death"})


def _group_bars(t, title, y_label, **kw):
    fig = px.bar(t, color="autopilot_group", color_discrete_map=GROUP_COLORS,
                 category_orders={"autopilot_group": GROUPS}, **kw)
    return style(fig, title, None, y_label)


def fig_group_sizes(df):
    t = df.groupby("autopilot_group").agg(Events=("deaths", "size"), Deaths=("deaths", "sum")).reset_index()
    t = t.melt("autopilot_group", var_name="measure", value_name="n")
    share = (df["autopilot_group"] != "No Autopilot claim").mean()
    return _group_bars(t, f"{share:.0%} of fatal events are linked to Autopilot", "Count",
                       x="measure", y="n", barmode="group", text_auto=True)


def fig_severity(df):
    t = comparison_table(df)[["Deaths per event"]].reset_index()
    fig = px.bar(t, x="Group", y="Deaths per event", color="Group", text_auto=".2f",
                 color_discrete_map=GROUP_COLORS, category_orders={"Group": GROUPS})
    fig = style(fig, "Deaths per event are close to 1.2 in every group", None, "Deaths per event")
    return fig.update_layout(showlegend=False)


def fig_multi_fatality(df):
    t = comparison_table(df)[["% multi-fatality"]].reset_index()
    fig = px.bar(t, x="Group", y="% multi-fatality", color="Group", text_auto=".1f",
                 color_discrete_map=GROUP_COLORS, category_orders={"Group": GROUPS})
    fig = style(fig, "Multi-fatality events: 16% to 19% in every group", None, "Events with 2+ deaths (%)")
    return fig.update_layout(showlegend=False)


def fig_who_dies_by_group(df):
    t = df.groupby("autopilot_group")[list(VICTIMS)].sum().reindex(GROUPS[::-1]).rename(columns=VICTIMS)
    pct = t.div(t.sum(axis=1), axis=0) * 100
    labels = [f"{g}<br>({t.loc[g].sum()} deaths)" for g in t.index]
    fig = go.Figure()
    for v in pct.columns:
        fig.add_bar(y=labels, x=pct[v], name=v, orientation="h", customdata=t[v], textangle=0,
                    text=[f"{p:.0f}%" if p >= 4 else "" for p in pct[v]], textposition="inside",
                    marker=dict(color=VICTIM_COLORS[v], line=dict(color="white", width=2)),
                    hovertemplate=v + ": %{customdata} deaths (%{x:.0f}%)<extra></extra>")
    fig.update_layout(barmode="stack")
    return style(fig, "In verified Autopilot events, 10 of 19 people killed were in another vehicle",
                 "Share of the group's deaths (%)", None, height=380)


def fig_group_by_year(df):
    t = df.groupby(["year", "autopilot_group"]).size().reset_index(name="events")
    fig = _group_bars(t, "Autopilot-linked events are a small part of every year", "Events", x="year", y="events")
    return fig.update_xaxes(dtick=1)


def _group_mix(df, col, order, colors, title):
    t = pd.crosstab(df["autopilot_group"], df[col]).reindex(index=GROUPS, columns=order, fill_value=0)
    pct = t.div(t.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for c, color in zip(order, colors):
        fig.add_bar(x=[g.replace(", ", ",<br>").replace(" Auto", "<br>Auto") for g in GROUPS], y=pct[c], name=c,
                    customdata=t[c], marker=dict(color=color, line=dict(color="white", width=2)),
                    text=[f"{p:.0f}%" if p >= 5 else "" for p in pct[c]], textposition="inside", textangle=0,
                    hovertemplate=c + ": %{customdata} events<extra></extra>")
    fig.update_layout(barmode="stack")
    return style(fig, title, None, "Share of events (%)")


def fig_group_models(df):
    return _group_mix(df, "model", MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#c4c4c4"],
                      "The model is known more often when Autopilot is involved")


def fig_group_usa(df):
    d = df.assign(region=df["country"].eq("USA").map({True: "USA", False: "Rest of the world"}))
    return _group_mix(d, "region", ["USA", "Rest of the world"], [BLUE, "#c4c4c4"],
                      "The USA dominates all three groups")
