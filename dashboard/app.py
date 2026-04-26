
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import os, sys

sys.path.insert(0, r"D:\kota_delivery_time")
from config import *

st.set_page_config(
    page_title="Kota Food Delivery Analyzer",
    page_icon="🍕",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv(FEATURES_FILE)

@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)

df = load_data()
model = load_model()

# ── Header ──────────────────────────────────────────
st.title("🍕 Kota Food Delivery Time Analyzer")
st.markdown("**When is the best time to order food in Kota?**")
st.markdown("Analyzing 43,000+ orders across 8 Kota zones — coaching breaks, exam seasons, festivals and more.")
st.divider()

# ── Sidebar ─────────────────────────────────────────
st.sidebar.header("🔍 Predict Delivery Time")
st.sidebar.markdown("Fill in your order details:")

zone = st.sidebar.selectbox("Your Zone", [
    "Vigyan_Nagar","Talwandi","Mahaveer_Nagar",
    "Dadabari","Aerodrome_Circle","Landmark_City",
    "Rangbari","Kunhari"
])

hour = st.sidebar.slider("Order Hour (24hr)", 0, 23, 19)
month = st.sidebar.selectbox("Month", range(1,13),
    format_func=lambda x: ["Jan","Feb","Mar","Apr","May","Jun",
                            "Jul","Aug","Sep","Oct","Nov","Dec"][x-1])
traffic = st.sidebar.selectbox("Traffic", ["Low","Medium","High","Jam"])
weather = st.sidebar.selectbox("Weather", ["Sunny","Cloudy","Windy","Fog","Stormy"])
vehicle = st.sidebar.slider("Vehicle Condition (1-3)", 1, 3, 2)
multiple = st.sidebar.selectbox("Multiple Deliveries", [0, 1, 2, 3])
rating = st.sidebar.slider("Rider Rating", 1.0, 5.0, 4.0, 0.1)
age = st.sidebar.slider("Rider Age", 20, 40, 28)

# ── Predict button ───────────────────────────────────
if st.sidebar.button("🚀 Predict Delivery Time", use_container_width=True):
    traffic_map = {"Low":1,"Medium":2,"High":3,"Jam":4}
    weather_map = {"Sunny":1,"Cloudy":2,"Windy":3,"Fog":4,"Stormy":5}

    is_coaching = 1 if (12<=hour<=13 or 18<=hour<=20) else 0
    is_exam     = 1 if month in [1,4,5,11,12] else 0
    is_fog      = 1 if month in [12,1] else 0
    is_summer   = 1 if month in [4,5,6] else 0
    is_monsoon  = 1 if month in [7,8,9] else 0
    is_weekend  = 1 if pd.Timestamp.now().dayofweek >= 5 else 0
    is_weeknight= 1 if (pd.Timestamp.now().dayofweek < 5 and hour >= 18) else 0

    features = np.array([[age, rating, 4.5, hour, month, 2,
                          vehicle, is_coaching, is_exam,
                          is_fog, is_summer, is_monsoon,
                          0, 0, is_weekend, is_weeknight,
                          traffic_map[traffic],
                          weather_map[weather], multiple]])

    pred = model.predict(features)[0]

    if pred <= 22:
        st.sidebar.success(f"✅ Estimated: **{pred:.0f} minutes** — Great time to order!")
    elif pred <= 27:
        st.sidebar.warning(f"⚠️ Estimated: **{pred:.0f} minutes** — Moderate delay expected")
    else:
        st.sidebar.error(f"🔴 Estimated: **{pred:.0f} minutes** — High delay! Try ordering later")

# ── Main dashboard ───────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Orders", f"{len(df):,}")
col2.metric("Avg Delivery Time", f"{df['Time_taken(min)'].mean():.1f} min")
col3.metric("Best Time", "8–10 AM")
col4.metric("Worst Time", "8–10 PM")
st.divider()

# ── Row 1: Hour chart + coaching comparison ───────────
c1, c2 = st.columns(2)

with c1:
    st.subheader("⏰ Delivery Time by Hour")
    hourly = df.groupby("Order_Hour")["Time_taken(min)"].mean().reset_index()
    hourly["color"] = hourly["Order_Hour"].apply(
        lambda h: "Coaching Rush" if (12<=h<=13 or 18<=h<=20) else "Normal")
    fig = px.bar(hourly, x="Order_Hour", y="Time_taken(min)",
                 color="color",
                 color_discrete_map={"Coaching Rush":"#e74c3c","Normal":"#3498db"},
                 labels={"Time_taken(min)":"Avg Time (min)","Order_Hour":"Hour"})
    fig.update_layout(showlegend=True, height=350)
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.subheader("🎓 Coaching Rush Impact")
    rush = df.groupby("coaching_rush")["Time_taken(min)"].mean().reset_index()
    rush.columns = ["Period","Avg Delay (min)"]
    fig2 = px.bar(rush, x="Period", y="Avg Delay (min)",
                  color="Avg Delay (min)", color_continuous_scale="RdYlGn_r",
                  height=350)
    fig2.update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Heatmap + zone table ───────────────────────
c3, c4 = st.columns(2)

with c3:
    st.subheader("📅 Delay Heatmap: Hour vs Day")
    pivot = df.pivot_table(values="Time_taken(min)",
                           index="Order_DayOfWeek",
                           columns="Order_Hour", aggfunc="mean")
    pivot.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    fig3 = px.imshow(pivot, color_continuous_scale="YlOrRd",
                     labels=dict(x="Hour",y="Day",color="Delay"),
                     height=350)
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.subheader("📍 Best Time by Zone")
    zone_hour = df.groupby(["Delivery_zone","Order_Hour"])["Time_taken(min)"].mean().reset_index()
    best = zone_hour.loc[zone_hour.groupby("Delivery_zone")["Time_taken(min)"].idxmin()]
    worst = zone_hour.loc[zone_hour.groupby("Delivery_zone")["Time_taken(min)"].idxmax()]
    best = best.rename(columns={"Order_Hour":"Best Hour","Time_taken(min)":"Min Delay"})
    worst = worst.rename(columns={"Order_Hour":"Worst Hour","Time_taken(min)":"Max Delay"})
    summary = best[["Delivery_zone","Best Hour","Min Delay"]].merge(
              worst[["Delivery_zone","Worst Hour","Max Delay"]], on="Delivery_zone")
    summary["Min Delay"] = summary["Min Delay"].round(1)
    summary["Max Delay"] = summary["Max Delay"].round(1)
    st.dataframe(summary, use_container_width=True, height=350)

# ── Row 3: Folium map ─────────────────────────────────
st.divider()
st.subheader("🗺️ Kota Delivery Delay Heatmap")
with open(HEATMAP_FILE, "r", encoding="utf-8") as f:
    map_html = f.read()
st.components.v1.html(map_html, height=500)

st.divider()
st.caption("Built by a CS student from Kota | Data: Kaggle + Kota zone mapping | Model: XGBoost RMSE 4.67 min")
