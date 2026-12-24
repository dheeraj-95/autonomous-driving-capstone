"""Autonomous Driving AI: Tab 1 finds vehicles in a road image, Tab 2 is the Autopilot safety dashboard."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import tesla_charts as tc

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Autonomous Driving AI", layout="wide")


# ------------------------------------------------------------------ Tab 1
@st.cache_resource(show_spinner="Loading the model...")
def get_model():
    from detector import load_best_model
    return load_best_model(ROOT)


def render_tab1():
    st.header("Vehicle detection")
    if not (ROOT / "outputs/best_model.json").exists():
        st.info("The detector is not trained yet. Run notebooks 01 to 05; notebook 05 selects and saves the model.")
        return
    from detector import predict_image

    model, info, class_names = get_model()
    st.caption(f"Model: {info['approach']}. " + ("Finds every vehicle in the image." if info["kind"] == "detector"
               else "Finds the largest vehicle in the image. It always looks for one, so raise the threshold for empty roads."))
    samples = sorted(p for p in (ROOT / "sample_images").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    source = st.radio("Image source", ["Sample image", "Upload your own"], horizontal=True)
    image = None
    if source == "Sample image" and samples:
        image = st.selectbox("Sample", samples, format_func=lambda p: p.stem).read_bytes()
    elif source == "Upload your own":
        upload = st.file_uploader("Road image", type=["jpg", "jpeg", "png"])
        image = upload.getvalue() if upload else None
    threshold = st.slider("Confidence threshold", 0.1, 0.9, 0.35, 0.05, help="0.35 gave the best balance on validation images: about 80% of boxes correct, about 56% of vehicles found.")

    if image:
        try:
            annotated, found = predict_image(image, model, info, class_names, threshold)
        except ValueError as error:
            st.error(str(error))
        else:
            left, right = st.columns([3, 2])
            left.image(annotated)
            if found:
                t = pd.DataFrame(found)[["class", "confidence"]]
                right.metric("Vehicles found", len(t))
                right.dataframe(t["class"].value_counts().rename("count"))
                right.dataframe(t.style.format({"confidence": "{:.0%}"}), hide_index=True)
            else:
                right.warning("No vehicle above this confidence. Try a lower threshold.")

    table = ROOT / "outputs/model_comparison.csv"
    if table.exists():
        with st.expander("Why this model? Scores of the three approaches"):
            scores = pd.read_csv(table)
            st.dataframe(scores, hide_index=True)
            long = scores.melt("model", ["accuracy", "macro_f1", "mean_iou", "iou_50"], "metric", "score")
            fig = px.bar(long, x="metric", y="score", color="model", barmode="group", text_auto=".2f",
                         color_discrete_sequence=["#257de0", "#f47230", "#00b894"])
            show(tc.style(fig, "Test scores on the largest vehicle", None, "Score (0 to 1)"), "tab1_scores")


# ------------------------------------------------------------------ Tab 2
@st.cache_data
def load_tesla():
    return pd.read_csv(ROOT / "data/tesla_deaths_clean.csv", parse_dates=["date"])


def show(fig, key, takeaway=None, where=st):
    """Title as page text and legend under the plot, so both wrap on a phone instead of overlapping."""
    where.markdown(f"**{fig.layout.title.text}**")
    fig.update_layout(title_text="", margin_t=30,
                      legend=dict(orientation="h", x=0, y=-0.3, yanchor="top"))
    where.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})
    if takeaway:
        where.markdown(takeaway)


def render_tab2():
    df = load_tesla()
    auto = df["autopilot_group"] != "No Autopilot claim"
    st.header("Tesla Autopilot and road safety")
    st.caption("Fatal events only, no miles driven: this compares fatal events, not crash rates. "
               "Data runs from April 2013 to 17 January 2023.")

    cards = [("Fatal events", len(df)), ("Deaths", df["deaths"].sum()),
             ("Years covered", f"{df['year'].min()}–{df['year'].max()}"),
             ("Autopilot-claimed events", (df["autopilot_claimed"] > 0).sum()),
             ("Verified Autopilot deaths", df["verified_ap_deaths"].sum())]
    for col, (label, value) in zip(st.columns(5), cards):
        col.metric(label, value)

    st.subheader("Autopilot vs non-Autopilot")
    st.markdown(
        f"**Finding.** Autopilot was claimed or verified in {auto.sum()} of {len(df)} fatal events, and verified in "
        f"{(df['verified_ap_deaths'] > 0).sum()}. Those events killed about as many people each as the rest "
        f"({df[auto]['deaths'].mean():.2f} against {df[~auto]['deaths'].mean():.2f}). In verified events the dead were more often "
        "in another vehicle and less often in the Tesla, but with 16 events that gap is within what chance alone can produce.")
    st.dataframe(tc.comparison_table(df))
    a, b = st.columns(2)
    show(tc.fig_group_sizes(df), "sizes", "Most fatal events carry no Autopilot claim at all.", a)
    show(tc.fig_severity(df), "severity", "No group stands out on deaths per event.", b)
    show(tc.fig_who_dies_by_group(df), "who_group",
         "The largest difference between the groups, but it rests on 19 verified deaths.")
    a, b = st.columns(2)
    show(tc.fig_multi_fatality(df), "multi", "The gap between groups is about three percentage points.", a)
    show(tc.fig_group_by_year(df), "group_year", "Verified events do not grow steadily: 5 in 2019, 1 in 2020, 5 in 2022.", b)
    a, b = st.columns(2)
    show(tc.fig_group_models(df), "group_models", "One possible reason: Autopilot cases may be investigated more closely.", a)
    show(tc.fig_group_usa(df), "group_usa", "215 of the 294 events in the file happened in the USA.", b)

    st.subheader("When and where")
    a, b = st.columns(2)
    show(tc.fig_events_per_year(df), "year", "2023 covers 17 days only. The Tesla fleet also grew over these years.", a)
    show(tc.fig_events_per_month(df), "month", "May 2022 is the peak, with 14 events.", b)
    a, b = st.columns(2)
    show(tc.fig_events_per_weekday(df), "weekday", "Weekends hold 35% of events in 29% of the week.", a)
    show(tc.fig_state_map(df), "map", "Florida is second, with 32 events.", b)
    a, b = st.columns(2)
    show(tc.fig_country(df), "country", "China is second, with 16 events.", a)
    show(tc.fig_heatmap(df, "country", "weekday", "Events by country and weekday", tc.WEEKDAYS), "country_day",
         "Outside the USA, no country has more than six events on any weekday.", b)
    show(tc.fig_heatmap(df, "country", "year", "Events by country and year"), "country_year",
         "Growth comes mainly from the USA.")
    us = df[df["country"] == "USA"]
    a, b = st.columns(2)
    show(tc.fig_heatmap(us, "state", "year", "Events by US state and year (12 busiest)", top=12), "state_year",
         "California leads in almost every year.", a)
    show(tc.fig_heatmap(us, "state", "weekday", "Events by US state and weekday (12 busiest)", tc.WEEKDAYS, 12), "state_day",
         "Only California and Florida have enough events to read a weekly pattern.", b)

    st.subheader("The death events")
    a, b = st.columns(2)
    show(tc.fig_victims_per_event(df), "victims", "47 events killed two or more people; the maximum is four.", a)
    show(tc.fig_driver_deaths(df), "drivers", "Each event has at most one Tesla driver, so events and drivers killed are equal.", b)
    a, b = st.columns(2)
    show(tc.fig_occupant_share(df), "occupants", "A minimum: the victim's role is missing in 8 events.", a)
    show(tc.fig_vru(df), "vru", "In only 1 event did a Tesla occupant die together with a cyclist or pedestrian.", b)
    a, b = st.columns(2)
    show(tc.fig_other_vehicle(df), "other", "The file counts deaths in other vehicles, not every collision with one.", a)
    show(tc.fig_who_died(df), "who", "12 of the 353 deaths have no recorded role.", b)

    st.subheader("Models and verified Autopilot deaths")
    a, b = st.columns(2)
    show(tc.fig_models(df), "models", "With this many unknowns, no model can be called more dangerous.", a)
    show(tc.fig_funnel(df), "funnel", "Fewer than half of the linked events are verified.", b)
    show(tc.fig_verified_per_year(df), "verified_year",
         "The black line adds deaths that carmakers must report to the US regulator, whether or not Autopilot was verified.")
    a, b = st.columns(2)
    show(tc.fig_verified_by(df, "model", "Model 3 has the most verified deaths, with 7"), "verified_model",
         "Small counts, and 5 deaths have no model on file.", a)
    show(tc.fig_verified_by(df, "country", "16 of 19 verified deaths were in the USA"), "verified_country",
         "China, Japan and Norway have one each.", b)

    with st.expander("About the data"):
        st.markdown("""
- **Source:** the capstone's *Tesla - Deaths.csv*. One row is one fatal event involving a Tesla.
- **Columns:** *Other vehicle* and *Cyclists/ Peds* count people killed, not vehicles hit. *Autopilot claimed* means someone said Autopilot was on; it has nothing to do with insurance.
- **Cleaning:** 13 summary and empty rows removed; dashes read as zero; year taken from the date, which changed 5 rows; *Holland* merged into *Netherlands*; state *HA* read as *HI*; 2 impossible model values set to Unknown.
- **Possible duplicates:** 3 events look like second entries of an earlier crash. They are kept so totals match the source. Without them there are 291 events and 348 deaths, and the finding does not change.
- **Limits:** fatal events only, no miles driven and no share of time on Autopilot, so nothing here shows whether Autopilot is safer or more dangerous than a human driver.
- **Privacy:** names of the people who died were removed.
""")


st.title("Autonomous Driving AI")
tab1, tab2 = st.tabs(["Vehicle Detection", "Autopilot Safety Dashboard"])
for tab, render in ((tab1, render_tab1), (tab2, render_tab2)):
    with tab:
        try:                       # a problem in one tab must never break the other
            render()
        except Exception as error:
            st.error(f"This tab could not be shown: {error}")
