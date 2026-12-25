"""Interactive supplier ranking demo.

Run from this folder with:   streamlit run app.py
First install the packages:       pip install -r requirements.txt
"""
import altair as alt
import pandas as pd
import streamlit as st

from main import CRITERIA, ahp_weights, load_data, rank_suppliers

st.set_page_config(page_title="Tedarikçi Değerlendirme", layout="wide")


@st.cache_data
def get_data():
    return load_data()


df = get_data()
ahp_w, _, _, cr = ahp_weights()
ahp_pct = {c: int(round(w * 100)) for c, w in zip(CRITERIA, ahp_w)}

# ---------------- Sidebar
st.sidebar.header("Kriter önem düzeyleri")
st.sidebar.caption("Kaydırıcılar göreli önemi gösterir; ağırlıklar toplamı 1 olacak şekilde ölçeklenir.")
for c in CRITERIA:
    st.session_state.setdefault(c, ahp_pct[c])
if st.sidebar.button("AHP ağırlıklarına dön"):
    for c in CRITERIA:
        st.session_state[c] = ahp_pct[c]
raw = {c: st.sidebar.slider(c, 0, 100, key=c) for c in CRITERIA}

st.sidebar.header("Veri filtresi")
year = st.sidebar.selectbox("Yıl", ["Tümü", 2022, 2023])
category = st.sidebar.selectbox("Ürün kategorisi", ["Tümü"] + sorted(df["Item_Category"].unique()))

# ---------------- Calculation
total = sum(raw.values())
if total == 0:
    st.warning("En az bir kriterin önemi sıfırdan büyük olmalı.")
    st.stop()
weights = [raw[c] / total for c in CRITERIA]

data = df.copy()
if year != "Tümü":
    data = data[data["Order_Year"] == year]
if category != "Tümü":
    data = data[data["Item_Category"] == category]

ind, ranking = rank_suppliers(data, weights)
_, base = rank_suppliers(data, ahp_w)

# ---------------- Layout
st.title("Tedarikçi Değerlendirme ve Sıralama Sistemi")
st.write(f"Seçili veri: **{len(data)} sipariş** · Yıl: **{year}** · Kategori: **{category}** · "
         f"AHP tutarlılık oranı: **{cr:.3f}**")

cols = st.columns(4)
for col, c, w, base_w in zip(cols, CRITERIA, weights, ahp_w):
    diff = round((w - base_w) * 100)
    col.metric(c, f"{w:.0%}", None if diff == 0 else f"{diff:+d} puan (AHP'ye göre)", delta_color="off")

left, right = st.columns([3, 2])
with left:
    st.subheader("Nihai puan")
    chart_df = ranking.reset_index()[["Supplier", "Final_Score"]]
    chart = (alt.Chart(chart_df)
             .mark_bar(color="#E8C9A0", cornerRadiusEnd=4)
             .encode(x=alt.X("Final_Score:Q", title="Nihai puan", scale=alt.Scale(domain=[0, 1])),
                     y=alt.Y("Supplier:N", title=None, sort="-x"),
                     tooltip=["Supplier", alt.Tooltip("Final_Score:Q", format=".3f")])
             .properties(height=300))
    st.altair_chart(chart, width="stretch")
with right:
    st.subheader("Sıralama")
    table = pd.DataFrame({
        "Sıra": ranking["Rank"],
        "Puan": ranking["Final_Score"].round(3),
        "AHP sırası": base["Rank"].reindex(ranking.index),
    })
    table.index.name = "Tedarikçi"
    table["Değişim"] = (table["AHP sırası"] - table["Sıra"]).map(
        lambda x: "–" if x == 0 else (f"▲ {x}" if x > 0 else f"▼ {-x}"))
    st.dataframe(table, width="stretch")

st.subheader("Kriter puanları (0–1, 1 = en iyi)")
st.dataframe(ranking[CRITERIA].round(3).rename_axis("Tedarikçi"), width="stretch")

with st.expander("Ham performans göstergeleri"):
    show = ind.loc[ranking.index, ["Order_Count", "Weighted_Saving_%", "Delivered_Rate_%",
                                   "Avg_Lead_Time_Days", "Avg_Known_Defect_Rate",
                                   "Non_Compliance_Rate_%"]]
    show.columns = ["Sipariş", "Tasarruf %", "Teslim edilen %", "Ort. teslim süresi (gün)",
                    "Bilinen kusur %", "Uygunsuzluk %"]
    st.dataframe(show.round(2).rename_axis("Tedarikçi"), width="stretch")

st.caption("Teslimat performansı = %50 teslim edilen sipariş oranı + %50 ortalama teslim süresi. "
           "Puanlar min-max normalizasyonu ile seçili veri içinde hesaplanır.")
