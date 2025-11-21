import streamlit as st
import pandas as pd
import altair as alt
import numpy as np

st.set_page_config(page_title="MLB Stuff Dashboard", layout="wide")

# --------------------------------------------------
# Load Data
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/pbp_2025_with_stuff.csv", low_memory=False)

    # Ensure proper datetime
    if df["Date"].dtype == object:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Ensure Stuff on 20–80 scale, round to nearest 5
    df["Stuff"] = 5 * (df["Stuff"] / 5).round()
    df["Stuff"] = df["Stuff"].clip(20, 80)

    return df

df = load_data()

# Remove PO (pitch outs / invalid pitch type)
df = df[df["TaggedPitchType"] != "PO"]

# Pitch color dictionary
pitch_colors = {
    "Fastball": "red",
    "Sinker": "navy",
    "Slider": "darkgreen",
    "Sweeper": "purple",
    "Curveball": "gold",
    "ChangeUp": "orange",
    "Splitter": "#FFB6C1",  # Light Pink
    "Cutter": "cyan",
}

color_scale = alt.Scale(domain=list(pitch_colors.keys()),
                        range=list(pitch_colors.values()))

# --------------------------------------------------
# Sidebar — Select Pitcher (sorted by Team → Last Name)
# --------------------------------------------------

# Helper: extract last name
def get_last_name(full_name):
    return full_name.split(",")[0].strip()  # "Gallen, Zac" → "Gallen"

df_pitcher_teams = (
    df.sort_values(["Pitcher", "Date"])  # chronological grouping for multiple teams
      .groupby("Pitcher")["PitcherTeam"]
      .apply(lambda x: list(dict.fromkeys(x.dropna())))  # preserve order, drop dupes
      .reset_index()
)

# Convert to readable label
df_pitcher_teams["TeamString"] = df_pitcher_teams["PitcherTeam"].apply(lambda t: "/".join(t))
df_pitcher_teams["LastName"] = df_pitcher_teams["Pitcher"].apply(get_last_name)
df_pitcher_teams["Display"] = (
    df_pitcher_teams["Pitcher"] + " — " + df_pitcher_teams["TeamString"]
)

# Sort by Team then Last Name
df_pitcher_teams = df_pitcher_teams.sort_values(["TeamString", "LastName"])

# Sidebar dropdown
selected_display = st.sidebar.selectbox(
    "Select a Pitcher:",
    df_pitcher_teams["Display"].unique()
)

# Map back to actual pitcher name
selected_pitcher = selected_display.split(" — ")[0]
team_str = df_pitcher_teams.loc[
    df_pitcher_teams["Pitcher"] == selected_pitcher, "TeamString"
].values[0]

df_p = df[df["Pitcher"] == selected_pitcher].copy()
hand = df_p["Hand"].iloc[0] if "Hand" in df_p.columns else "?"

st.title(f"⚾ {selected_pitcher} — {hand}HP | {team_str}")



# --------------------------------------------------
# Table — Avg Stuff by Pitch Type + Color Tags
# --------------------------------------------------
pitch_summary = (
    df_p.groupby("TaggedPitchType")
    .agg(AvgStuff=("Stuff", "mean"), Pitches=("Stuff", "count"))
    .reset_index()
)

# Round & clip but DO NOT cast to int yet
pitch_summary["AvgStuff"] = 5 * (pitch_summary["AvgStuff"] / 5).round()
pitch_summary["AvgStuff"] = pitch_summary["AvgStuff"].clip(20, 80)

# Sort — still numeric behind the scenes
pitch_summary = pitch_summary.sort_values(
    "AvgStuff",
    ascending=False,
    na_position="last"
).reset_index(drop=True)

# Create display-only integer column
pitch_summary["AvgStuffDisplay"] = pitch_summary["AvgStuff"].fillna("").apply(
    lambda x: f"{int(x):d}" if pd.notna(x) else ""
)

# Color dots
def color_dot(pt):
    return (
        f"<span style='color:{pitch_colors.get(pt, 'gray')}; font-size:20px;'>●</span>"
    )

pitch_summary[" "] = pitch_summary["TaggedPitchType"].map(color_dot)

# Display the clean table — no decimals!
st.subheader("Stuff Grades (20-80)")
st.write(
    pitch_summary[[" ", "TaggedPitchType", "AvgStuffDisplay", "Pitches"]]
    .rename(columns={" ": "", "AvgStuffDisplay": "AvgStuff"})
    .to_html(escape=False, index=False),
    unsafe_allow_html=True
)




import plotly.express as px
import plotly.graph_objects as go

st.subheader("Pitch Movement Plot")

df_scatter = df_p.dropna(subset=["HorzBreak", "InducedVertBreak"]).copy()

# Pitch color dictionary
pitch_colors = {
    "Fastball": "red",
    "Sinker": "navy",
    "Slider": "darkgreen",
    "Sweeper": "purple",
    "Curveball": "gold",
    "ChangeUp": "orange",
    "Splitter": "#FFB6C1",
    "Cutter": "cyan",
}

fig = px.scatter(
    df_scatter,
    x="HorzBreak",
    y="InducedVertBreak",
    color="TaggedPitchType",
    color_discrete_map=pitch_colors,
    hover_data={
        "TaggedPitchType": True,
        "Stuff": True,
        "RelSpeed": True,
        "InducedVertBreak": True,
        "HorzBreak": True,
        "Pitcher": False,       # Hide extra noise
        "PitcherTeam": False
    },
)

# Axis styling + strict pitch break ranges
fig.update_xaxes(title="Horizontal Break (inches)", range=[-30, 30], zeroline=True, zerolinecolor="black", zerolinewidth=1)
fig.update_yaxes(title="Induced Vertical Break (inches)", range=[-30, 30], zeroline=True, zerolinecolor="black", zerolinewidth=1)

# Make dots semi-transparent + larger
fig.update_traces(marker=dict(size=9, opacity=0.75))

fig.update_layout(
    width=800,
    height=550,
    title="",
    legend_title="Pitch Type",
    plot_bgcolor="white"
)

st.plotly_chart(fig, use_container_width=True)




# --------------------------------------------------
# Rolling 30-Day Stuff Trend — PLOTLY VERSION
# --------------------------------------------------
st.subheader("Stuff Grade Rolling Average")

df_roll = df_p.dropna(subset=["Date", "Stuff"]).copy()

if len(df_roll) > 5:
    df_roll = df_roll.sort_values("Date")

    fig_roll = go.Figure()

    for pt, group in df_roll.groupby("TaggedPitchType"):
        group = group.set_index("Date").sort_index()

        group["RollingStuff"] = (
            group["Stuff"]
            .rolling("30D", min_periods=3)
            .mean()
        )

        fig_roll.add_trace(go.Scatter(
            x=group.index,
            y=group["RollingStuff"],
            mode="lines",
            name=pt,
            line=dict(color=pitch_colors.get(pt, "gray"), width=3),
            hovertemplate=f"{pt}<br>Date=%{{x}}<br>Stuff=%{{y:.1f}}<extra></extra>"
        ))

    fig_roll.update_layout(
        title=f"",
        width=900,
        height=350,
        yaxis=dict(title="Rolling Avg Stuff", range=[20, 80], dtick=10),
        xaxis=dict(title="Date"),
        plot_bgcolor="white",
        legend_title_text="Pitch Type"
    )

    # Add center reference line @ 50
    fig_roll.add_hline(y=50, line_dash="dot", line_color="black")

    st.plotly_chart(fig_roll, use_container_width=True)

else:
    st.info("Not enough pitches for rolling Stuff trend.")
