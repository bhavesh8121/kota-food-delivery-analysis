
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
import os, sys
import folium
from folium.plugins import HeatMap, Fullscreen, MiniMap
from branca.colormap import LinearColormap


openrouter_api_key = st.secrets.get("OPENROUTER_API_KEY", os.getenv("OPENROUTER_API_KEY"))


st.set_page_config(
    page_title="Kota Food Delivery Analyzer",
    page_icon="🍕",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("data/processed/kota_features.csv")

@st.cache_resource
def load_model():
    with open("models/xgboost_model.pkl", "rb") as f:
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

# ── Row 3: Interactive Folium map ─────────────────────
st.divider()
st.subheader("🗺️ Kota Delivery Delay Map")

map_col, rank_col = st.columns([3, 1])

with rank_col:
    zone_stats = df.groupby("Delivery_zone").agg(
        avg_delay=("Time_taken(min)", "mean"),
        orders=("Time_taken(min)", "count")
    ).reset_index().sort_values("avg_delay")
    st.markdown("**Fastest delivery zones**")
    for rank, row in enumerate(zone_stats.itertuples(index=False), start=1):
        st.caption(f"{rank}. {row.Delivery_zone.replace('_', ' ')} — {row.avg_delay:.1f} min")

with map_col:
    zone_choice = st.selectbox(
        "Focus map on",
        ["All zones"] + sorted(df["Delivery_zone"].dropna().unique().tolist()),
        key="map_zone_choice",
        label_visibility="collapsed"
    )

    @st.cache_data(show_spinner=False)
    def build_delivery_map(data, focus_zone):
        zone_summary = data.groupby("Delivery_zone").agg(
            lat=("Delivery_location_latitude", "mean"),
            lon=("Delivery_location_longitude", "mean"),
            avg_delay=("Time_taken(min)", "mean"),
            orders=("Time_taken(min)", "count")
        ).reset_index()

        center_lat = data["Delivery_location_latitude"].mean()
        center_lon = data["Delivery_location_longitude"].mean()
        zoom = 12
        if focus_zone != "All zones":
            focused = zone_summary[zone_summary["Delivery_zone"] == focus_zone]
            if not focused.empty:
                center_lat = float(focused.iloc[0]["lat"])
                center_lon = float(focused.iloc[0]["lon"])
                zoom = 14

        kota_map = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=zoom,
            tiles="OpenStreetMap",
            control_scale=True
        )

        title_html = '''
        <div style="position: fixed; top: 15px; left: 50px; z-index: 9999;
                    background: rgba(255,255,255,0.94); border-radius: 10px;
                    padding: 10px 14px; box-shadow: 0 2px 12px rgba(0,0,0,.18);
                    font-family: Arial;">
          <b>Average delivery delay</b><br><span style="font-size:12px;color:#555">Circle size = order volume</span>
        </div>
        '''
        kota_map.get_root().html.add_child(folium.Element(title_html))

        colors = LinearColormap(["#2ca25f", "#feb24c", "#e31a1c"],
                                vmin=zone_summary["avg_delay"].min(),
                                vmax=zone_summary["avg_delay"].max(),
                                caption="Average delay (minutes)")
        colors.add_to(kota_map)

        zone_hour = data.groupby(["Delivery_zone", "Order_Hour"])["Time_taken(min)"].mean().reset_index()
        heat_data = data[["Delivery_location_latitude", "Delivery_location_longitude", "Time_taken(min)"]]
        heat_data = heat_data.dropna().sample(min(3500, len(heat_data)), random_state=42)
        HeatMap(
            heat_data.values.tolist(),
            min_opacity=0.15,
            radius=16,
            blur=22,
            max_zoom=13,
            gradient={0.2: "#2c7fb8", 0.5: "#41ab5d", 0.75: "#feb24c", 1.0: "#e31a1c"}
        ).add_to(kota_map)

        for row in zone_summary.itertuples(index=False):
            if focus_zone != "All zones" and row.Delivery_zone != focus_zone:
                continue

            zone_hours = zone_hour[zone_hour["Delivery_zone"] == row.Delivery_zone]
            if zone_hours.empty:
                best_hour, worst_hour = "—", "—"
                best_delay, worst_delay = 0, 0
            else:
                best_row = zone_hours.loc[zone_hours["Time_taken(min)"].idxmin()]
                worst_row = zone_hours.loc[zone_hours["Time_taken(min)"].idxmax()]
                best_hour = f"{int(best_row['Order_Hour']):02d}:00"
                worst_hour = f"{int(worst_row['Order_Hour']):02d}:00"
                best_delay = float(best_row["Time_taken(min)"])
                worst_delay = float(worst_row["Time_taken(min)"])

            zone_name = row.Delivery_zone.replace("_", " ")
            popup = folium.Popup(f"""
                <div style='font-family:Arial;min-width:190px'>
                  <h4 style='margin-bottom:6px'>{zone_name}</h4>
                  <b>Avg delay:</b> {row.avg_delay:.1f} minutes<br>
                  <b>Orders:</b> {int(row.orders):,}<br>
                  <b>Best time:</b> {best_hour} ({best_delay:.1f} min)<br>
                  <b>Worst time:</b> {worst_hour} ({worst_delay:.1f} min)
                </div>
            """, max_width=260)

            radius = 12 + min(18, row.orders / data["Delivery_zone"].value_counts().max() * 18)
            folium.CircleMarker(
                location=[row.lat, row.lon],
                radius=radius,
                color="#ffffff",
                weight=2,
                fill=True,
                fill_color=colors(row.avg_delay),
                fill_opacity=0.92,
                popup=popup,
                tooltip=f"<b>{zone_name}</b>: {row.avg_delay:.1f} min average"
            ).add_to(kota_map)

        folium.TileLayer("OpenStreetMap", name="Street map").add_to(kota_map)
        folium.TileLayer(
            tiles="https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png",
            attr="&copy; OpenStreetMap &copy; CARTO",
            name="Light map",
            subdomains="abcd",
            max_zoom=20
        ).add_to(kota_map)
        folium.LayerControl(collapsed=False).add_to(kota_map)
        Fullscreen(position="topright").add_to(kota_map)
        MiniMap(toggle_display=True, position="bottomleft").add_to(kota_map)

        return kota_map._repr_html_()

    map_html = build_delivery_map(df, zone_choice)
    st.components.v1.html(map_html, height=540, scrolling=False)

st.divider()
st.caption("Built by a CS student from Kota | Data: Kaggle + Kota zone mapping | Model: XGBoost RMSE 4.67 min")
