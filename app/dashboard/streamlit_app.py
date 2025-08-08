import os, requests, pandas as pd, plotly.express as px, plotly.graph_objects as go
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="NFL 90s Grit", layout="wide")

# --- 90s Gritty Theme ---
with open(os.path.join(os.path.dirname(__file__), "assets", "styles.css")) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown('<div class="crt-title">NFL 90s Grit • Analytics Lab</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
position = col1.selectbox("Position", ["All","QB","RB","WR","TE"])
team = col2.text_input("Team (e.g., KC, PHI, BAL)", "")
season = col3.number_input("Season filter", min_value=1999, max_value=2100, value=2024, step=1)
week = col4.number_input("Week filter (optional)", min_value=1, max_value=22, value=1, step=1)

def api_get(path, params=None):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None

params = {}
if position and position != "All": params["position"] = position
if team: params["team"] = team.upper()
if season: params["season"] = int(season)
if week: params["week"] = int(week)

data = api_get("/features", params=params)
preds = api_get("/predict", params=params)

if not data or "rows" not in data or len(data["rows"]) == 0:
    st.warning("No feature rows found. Did you run `make ingest`, `make features`, and `make train`?")
    st.stop()

df = pd.DataFrame(data["rows"])
st.markdown("### 🏈 EDA")
c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(df, x="fantasy_points", nbins=40, title="Fantasy Points Distribution")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    # usage vs fantasy points
    fig2 = px.scatter(df, x="usage_share", y="fantasy_points", trendline="ols", title="Usage Share vs Fantasy Points", hover_data=["player_name","team","position"])
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.markdown("### 📈 Rolling Performance")
player = st.selectbox("Player (for rolling view)", sorted(df["player_name"].dropna().unique().tolist()))
pdf = df[df["player_name"]==player].sort_values(["season","week"])
fig3 = go.Figure()
fig3.add_trace(go.Scatter(x=pdf["week"], y=pdf["fantasy_points"], mode="lines+markers", name="Fantasy Points"))
if "roll3_fp" in pdf:
    fig3.add_trace(go.Scatter(x=pdf["week"], y=pdf["roll3_fp"], mode="lines", name="Roll3 FP"))
st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")
st.markdown("### 🔮 Model Predictions (Next Week FP)")
if preds and "predictions" in preds:
    p = pd.DataFrame(preds["predictions"])
    st.dataframe(p.head(50))
else:
    st.info("No predictions available. Ensure the model is trained.")
