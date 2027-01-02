"""
Smart Street Light Agent — Interactive Streamlit Dashboard
-----------------------------------------------------------
An autonomous AI & Data Science web application that simulates a city-wide
smart street lighting network. Uses a Random Forest Regressor combined with
safety-first policy guardrails to dynamically dim lights based on ambient lux,
traffic density, pedestrian activity, and weather conditions.
"""

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent import SmartStreetLightAgent
from data_generator import save_default_datasets

st.set_page_config(
    page_title="Smart Street Light Agent",
    page_icon="💡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "data"
LIGHTS_PATH = os.path.join(DATA_DIR, "streetlights.csv")
TELEMETRY_PATH = os.path.join(DATA_DIR, "telemetry_history.csv")


@st.cache_data
def load_data():
    if not (os.path.exists(LIGHTS_PATH) and os.path.exists(TELEMETRY_PATH)):
        save_default_datasets(DATA_DIR)
    lights_df = pd.read_csv(LIGHTS_PATH)
    telemetry_df = pd.read_csv(TELEMETRY_PATH)
    return lights_df, telemetry_df


@st.cache_resource
def load_agent(telemetry_df: pd.DataFrame) -> SmartStreetLightAgent:
    return SmartStreetLightAgent(telemetry_df)


lights_df, telemetry_df = load_data()
agent = load_agent(telemetry_df)

# --- Sidebar Controls ---
st.sidebar.title("Control Panel")
st.sidebar.caption("Simulate real-time city conditions for the autonomous lighting agent.")

hour = st.sidebar.slider("Hour of Day (24h)", 0, 23, 20)
day_type = st.sidebar.radio("Day Type", ["Weekday", "Weekend"], horizontal=True)
is_weekend = 1 if day_type == "Weekend" else 0
weather = st.sidebar.selectbox("Weather Condition", ["Clear", "Cloudy", "Rain", "Fog"])

default_lux = 10 if (hour < 6 or hour > 18) else 450
ambient_lux = st.sidebar.slider("Ambient Light (Lux)", 0, 900, default_lux, step=10)
traffic_scale = st.sidebar.slider("Traffic Multiplier", 0.2, 1.5, 1.0, 0.1)
pedestrian_scale = st.sidebar.slider("Pedestrian Multiplier", 0.2, 1.5, 1.0, 0.1)

st.sidebar.divider()
st.sidebar.subheader("Agent Policies")
energy_saver_mode = st.sidebar.toggle("Eco-Saver Mode (-18%)", value=False)
emergency_override = st.sidebar.toggle("Emergency 100% Override", value=False)

st.sidebar.divider()
st.sidebar.info(
    f"**ML Model Metrics**\n"
    f"- Algorithm: Random Forest\n"
    f"- Test MAE: {agent.metrics['mae']}%\n"
    f"- Test R²: {agent.metrics['r2']}"
)

# Run agent across fleet
fleet_df = agent.evaluate_fleet(
    lights_df=lights_df,
    hour=hour,
    is_weekend=is_weekend,
    weather=weather,
    ambient_lux=ambient_lux,
    traffic_scale=traffic_scale,
    pedestrian_scale=pedestrian_scale,
    emergency_override=emergency_override,
    energy_saver_mode=energy_saver_mode,
)
impact = agent.summarize_impact(fleet_df)

# --- Header ---
st.title("Smart Street Light Agent")
st.markdown(
    "Autonomous, ML-powered adaptive lighting control for energy optimization, "
    "public safety, and predictive fault diagnostics."
)

# --- KPI Row ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Smart Load", f"{impact['smart_kw']} kW", delta=f"-{impact['saved_kw']} kW vs baseline")
c2.metric("Energy Savings", f"{impact['savings_pct']}%")
c3.metric("CO₂ Saved / hr", f"{impact['hourly_co2_saved_kg']} kg")
c4.metric("Cost Saved / hr", f"${impact['hourly_cost_saved_usd']:.2f}")
c5.metric(
    "Grid Health",
    f"{impact['active_lights']} Active",
    delta=f"{impact['faulty_lights']} Faulty",
    delta_color="inverse",
)

st.divider()

# --- Main Tabs ---
tab_grid, tab_analytics, tab_decision, tab_health = st.tabs([
    "Live Grid Map",
    "Energy Analytics",
    "Agent Decision Log",
    "Fault Diagnostics",
])

with tab_grid:
    st.subheader("City Street Light Network (60 Nodes across 4 Zones)")
    col_map, col_zone = st.columns([2, 1])

    with col_map:
        fig_map = px.scatter(
            fleet_df,
            x="longitude",
            y="latitude",
            color="dimming_pct",
            symbol="zone",
            size="rated_wattage",
            hover_data=["light_id", "zone", "status", "dimming_pct", "smart_watts", "agent_reason"],
            color_continuous_scale="YlOrRd",
            range_color=[0, 100],
            labels={"dimming_pct": "Dimming %"},
            title=f"Spatial Dimming Map — {hour:02d}:00 | {weather} | {ambient_lux} lux",
        )
        fig_map.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_map, use_container_width=True)

    with col_zone:
        zone_summary = (
            fleet_df.groupby("zone", as_index=False)
            .agg(
                avg_dimming=("dimming_pct", "mean"),
                smart_watts=("smart_watts", "sum"),
                baseline_watts=("baseline_watts", "sum"),
            )
        )
        fig_zone = go.Figure()
        fig_zone.add_trace(go.Bar(
            x=zone_summary["zone"],
            y=zone_summary["baseline_watts"],
            name="Baseline (W)",
            marker_color="#94a3b8",
        ))
        fig_zone.add_trace(go.Bar(
            x=zone_summary["zone"],
            y=zone_summary["smart_watts"],
            name="Smart Agent (W)",
            marker_color="#f59e0b",
        ))
        fig_zone.update_layout(
            barmode="group",
            title="Power Draw by Zone (W)",
            height=480,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_zone, use_container_width=True)

with tab_analytics:
    st.subheader("Historical 24-Hour Consumption & Savings Profile")
    hourly = (
        telemetry_df.groupby("hour", as_index=False)
        .agg(
            smart_kwh=("smart_kwh_per_light", "mean"),
            baseline_kwh=("baseline_kwh_per_light", "mean"),
            avg_dimming=("optimal_dimming_pct", "mean"),
        )
    )
    hourly["smart_total_kw"] = hourly["smart_kwh"] * len(lights_df)
    hourly["baseline_total_kw"] = hourly["baseline_kwh"] * len(lights_df)

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=hourly["hour"],
        y=hourly["baseline_total_kw"],
        mode="lines+markers",
        name="Conventional (100% ON at night)",
        line=dict(color="#64748b", dash="dash"),
    ))
    fig_line.add_trace(go.Scatter(
        x=hourly["hour"],
        y=hourly["smart_total_kw"],
        mode="lines+markers",
        name="Smart Street Light Agent",
        line=dict(color="#10b981", width=3),
        fill="tonexty",
        fillcolor="rgba(16, 185, 129, 0.15)",
    ))
    fig_line.update_layout(
        xaxis_title="Hour of Day",
        yaxis_title="Fleet Power (kW)",
        title="Average Daily Load Comparison",
        height=420,
    )
    st.plotly_chart(fig_line, use_container_width=True)

    zone_dim = (
        telemetry_df.groupby(["hour", "zone"], as_index=False)["optimal_dimming_pct"]
        .mean()
    )
    fig_zline = px.line(
        zone_dim,
        x="hour",
        y="optimal_dimming_pct",
        color="zone",
        title="Adaptive Dimming Profile by Zone",
        labels={"optimal_dimming_pct": "Avg Dimming (%)", "hour": "Hour of Day"},
    )
    fig_zline.update_layout(height=360)
    st.plotly_chart(fig_zline, use_container_width=True)

with tab_decision:
    st.subheader("Explainable Agent Decisions")
    st.caption("Inspect the exact dimming level and rule/ML rationale for every street light.")
    selected_zone = st.multiselect(
        "Filter by Zone",
        options=sorted(fleet_df["zone"].unique()),
        default=sorted(fleet_df["zone"].unique()),
    )
    filtered = fleet_df[fleet_df["zone"].isin(selected_zone)]
    st.dataframe(
        filtered[["light_id", "zone", "status", "rated_wattage", "dimming_pct", "smart_watts", "savings_watts", "agent_reason"]],
        use_container_width=True,
        hide_index=True,
    )

with tab_health:
    st.subheader("Predictive Fault & Maintenance Diagnostics")
    alerts = fleet_df[fleet_df["status"] != "Active"].sort_values("health_score")
    if len(alerts) > 0:
        st.warning(f"{len(alerts)} node(s) require inspection or maintenance.")
        st.dataframe(
            alerts[["light_id", "zone", "status", "health_score", "install_year", "agent_reason"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("All street lights are operating normally.")

    fig_health = px.histogram(
        fleet_df,
        x="health_score",
        color="zone",
        nbins=15,
        title="Fleet Health Score Distribution",
        labels={"health_score": "Health Score (0–100)"},
    )
    fig_health.update_layout(height=360)
    st.plotly_chart(fig_health, use_container_width=True)
