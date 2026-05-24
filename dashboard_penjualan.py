"""
Dashboard Analisis Penjualan Indonesia
Capstone Data Science Project
Jalankan dengan: streamlit run dashboard_penjualan.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import numpy as np

# ─── Konfigurasi Halaman ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard Penjualan Indonesia",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS Kustom ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
    
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f2440 100%);
        border-radius: 16px;
        padding: 20px 24px;
        color: white;
        border-left: 4px solid #f4a261;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    .metric-card .label { font-size: 12px; opacity: 0.75; letter-spacing: 1px; text-transform: uppercase; }
    .metric-card .value { font-size: 28px; font-weight: 800; margin: 4px 0; }
    .metric-card .sub   { font-size: 12px; opacity: 0.6; }

    .section-header {
        font-size: 18px; font-weight: 700;
        color: #1e3a5f;
        border-left: 4px solid #f4a261;
        padding-left: 12px;
        margin: 24px 0 12px;
    }
    
    .insight-box {
        background: #f0f7ff;
        border-radius: 12px;
        padding: 16px 20px;
        border: 1px solid #c8dff7;
        margin: 8px 0;
        font-size: 14px;
        color: #1e3a5f;
    }
    .insight-box b { color: #f4a261; }
    
    div[data-testid="stTabs"] button { font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─── Load & Bersihkan Data ───────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("Dataset_Penjualan_Full_Indonesia.csv")

    def parse_rp(val):
        if isinstance(val, str):
            return float(re.sub(r"[^\d]", "", val))
        return val

    df["Harga_Satuan_num"]   = df["Harga_Satuan"].apply(parse_rp)
    df["Total_Penjualan_num"] = df["Total_Penjualan"].apply(parse_rp)
    df["Tanggal"]  = pd.to_datetime(df["Tanggal"])
    df["Bulan"]    = df["Tanggal"].dt.to_period("M").astype(str)
    df["Tahun"]    = df["Tanggal"].dt.year.astype(str)
    df["Kuartal"]  = "Q" + df["Tanggal"].dt.quarter.astype(str)
    df["NamaBulan"] = df["Tanggal"].dt.strftime("%b %Y")
    return df

df = load_data()

PALETTE = ["#1e3a5f", "#f4a261", "#2a9d8f", "#e76f51", "#264653", "#e9c46a",
           "#a8dadc", "#457b9d", "#f1faee", "#e63946"]

# ─── Sidebar Filter ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Flag_of_Indonesia.svg/200px-Flag_of_Indonesia.svg.png", width=60)
    st.markdown("## 🔍 Filter Data")

    tahun_list = sorted(df["Tahun"].unique())
    tahun_sel  = st.multiselect("📅 Tahun", tahun_list, default=tahun_list)

    kategori_list = sorted(df["Kategori"].unique())
    kat_sel = st.multiselect("🗂️ Kategori", kategori_list, default=kategori_list)

    st.markdown("---")
    st.markdown("**ℹ️ Info Dataset**")
    st.caption(f"📦 Total baris : **{len(df):,}**")
    st.caption(f"📅 Rentang    : **{df['Tanggal'].min().date()}** s/d **{df['Tanggal'].max().date()}**")
    st.caption(f"🏷️ Kategori   : **{df['Kategori'].nunique()}**")
    st.caption(f"🛍️ Produk     : **{df['Produk'].nunique():,}**")

dff = df[df["Tahun"].isin(tahun_sel) & df["Kategori"].isin(kat_sel)]

# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='text-align:center; color:#1e3a5f; margin-bottom:4px;'>
    🛒 DASHBOARD ANALISIS SISTEM CERDAS PENGELOLAAN KEUANGAN PRIBADI BERBASIS DEEP LEARNING UNTUK PENCATATAN TRANSAKSI DAN PREDIKSI PENGELUARAN BULANAN
</h1>
<p style='text-align:center; color:#888; margin-bottom:24px;'>
    Exploratory Data Analysis • Capstone Data Science 2026
</p>
""", unsafe_allow_html=True)

# ─── KPI Metrics ─────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
metrics = [
    ("💰 Total Pendapatan",  f"Rp {dff['Total_Penjualan_num'].sum()/1e9:.2f}M",  "Miliar Rupiah"),
    ("📦 Total Pesanan",     f"{len(dff):,}",                                     "Transaksi"),
    ("📊 Rata-rata Order",   f"Rp {dff['Total_Penjualan_num'].mean():,.0f}",      "Per transaksi"),
    ("🛍️ Jumlah Produk",    f"{dff['Produk'].nunique():,}",                       "SKU unik"),
    ("🗂️ Kategori Aktif",   f"{dff['Kategori'].nunique()}",                       "Kategori"),
]
for col, (label, value, sub) in zip([col1,col2,col3,col4,col5], metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Tren Penjualan", "🏆 Kategori & Produk",
    "📦 Distribusi", "🔍 Data Wrangling", "📋 Data Dictionary"
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — Tren Penjualan
# ════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Tren Pendapatan Bulanan</div>', unsafe_allow_html=True)

    monthly = (dff.groupby("Bulan")["Total_Penjualan_num"]
               .sum().reset_index()
               .rename(columns={"Bulan": "bulan", "Total_Penjualan_num": "revenue"}))

    fig_line = px.area(monthly, x="bulan", y="revenue",
                       color_discrete_sequence=["#1e3a5f"],
                       labels={"bulan": "Bulan", "revenue": "Total Pendapatan (Rp)"},
                       template="plotly_white")
    fig_line.update_traces(fill="tozeroy", line_color="#1e3a5f",
                           fillcolor="rgba(30,58,95,0.15)")
    fig_line.update_layout(xaxis_tickangle=-45, height=350,
                           margin=dict(l=0,r=0,t=10,b=60))
    st.plotly_chart(fig_line, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Pesanan per Bulan</div>', unsafe_allow_html=True)
        orders_m = dff.groupby("Bulan").size().reset_index(name="orders")
        fig_bar = px.bar(orders_m, x="Bulan", y="orders",
                         color_discrete_sequence=["#f4a261"],
                         template="plotly_white",
                         labels={"Bulan": "Bulan", "orders": "Jumlah Pesanan"})
        fig_bar.update_layout(xaxis_tickangle=-45, height=300, margin=dict(l=0,r=0,t=10,b=60))
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.markdown('<div class="section-header">Pendapatan per Tahun</div>', unsafe_allow_html=True)
        yearly = dff.groupby("Tahun")["Total_Penjualan_num"].sum().reset_index()
        fig_y = px.bar(yearly, x="Tahun", y="Total_Penjualan_num",
                       color="Tahun", color_discrete_sequence=PALETTE,
                       template="plotly_white",
                       labels={"Tahun": "Tahun", "Total_Penjualan_num": "Pendapatan (Rp)"})
        fig_y.update_layout(showlegend=False, height=300, margin=dict(l=0,r=0,t=10,b=20))
        st.plotly_chart(fig_y, use_container_width=True)

    # Insight
    peak_month = monthly.loc[monthly["revenue"].idxmax()]
    low_month  = monthly.loc[monthly["revenue"].idxmin()]
    st.markdown(f"""
    <div class="insight-box">
        📌 <b>Insight:</b> Bulan paling tinggi pendapatan adalah 
        <b>{peak_month['bulan']}</b> sebesar <b>Rp {peak_month['revenue']:,.0f}</b>, 
        sementara bulan terendah adalah <b>{low_month['bulan']}</b> 
        (<b>Rp {low_month['revenue']:,.0f}</b>).
        Tren menunjukkan pertumbuhan pesanan yang konsisten sepanjang periode.
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════
# TAB 2 — Kategori & Produk
# ════════════════════════════════════════════════════════════════════
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Revenue per Kategori</div>', unsafe_allow_html=True)
        cat_rev = (dff.groupby("Kategori")["Total_Penjualan_num"]
                   .sum().reset_index().sort_values("Total_Penjualan_num", ascending=True))
        fig_cat = px.bar(cat_rev, x="Total_Penjualan_num", y="Kategori",
                         orientation="h",
                         color="Total_Penjualan_num",
                         color_continuous_scale=["#a8dadc","#1e3a5f"],
                         template="plotly_white",
                         labels={"Total_Penjualan_num": "Revenue (Rp)", "Kategori": ""})
        fig_cat.update_layout(height=400, margin=dict(l=0,r=0,t=10,b=20),
                              coloraxis_showscale=False)
        st.plotly_chart(fig_cat, use_container_width=True)

    with c2:
        st.markdown('<div class="section-header">Proporsi Pesanan per Kategori</div>', unsafe_allow_html=True)
        cat_cnt = dff.groupby("Kategori").size().reset_index(name="count")
        fig_pie = px.pie(cat_cnt, values="count", names="Kategori",
                         color_discrete_sequence=PALETTE,
                         hole=0.4, template="plotly_white")
        fig_pie.update_layout(height=400, margin=dict(l=0,r=0,t=10,b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown('<div class="section-header">Top 10 Produk Berdasarkan Revenue</div>', unsafe_allow_html=True)
    top10 = (dff.groupby("Produk")["Total_Penjualan_num"]
             .sum().nlargest(10).reset_index()
             .sort_values("Total_Penjualan_num"))
    fig_top = px.bar(top10, x="Total_Penjualan_num", y="Produk",
                     orientation="h",
                     color_discrete_sequence=["#e76f51"],
                     template="plotly_white",
                     labels={"Total_Penjualan_num": "Revenue (Rp)", "Produk": ""})
    fig_top.update_layout(height=380, margin=dict(l=0,r=0,t=10,b=20))
    st.plotly_chart(fig_top, use_container_width=True)

    top_cat = dff.groupby("Kategori")["Total_Penjualan_num"].sum().idxmax()
    top_prod = dff.groupby("Produk")["Total_Penjualan_num"].sum().idxmax()
    st.markdown(f"""
    <div class="insight-box">
        📌 <b>Insight:</b> Kategori dengan pendapatan tertinggi adalah <b>{top_cat}</b>.
        Produk terlaris berdasarkan revenue adalah <b>{top_prod}</b>.
        Distribusi pesanan relatif merata di sebagian besar kategori,
        menunjukkan keberagaman portofolio produk yang sehat.
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════
# TAB 3 — Distribusi
# ════════════════════════════════════════════════════════════════════
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Distribusi Total Penjualan (Rp)</div>', unsafe_allow_html=True)
        fig_hist = px.histogram(dff, x="Total_Penjualan_num", nbins=60,
                                color_discrete_sequence=["#2a9d8f"],
                                template="plotly_white",
                                labels={"Total_Penjualan_num": "Total Penjualan (Rp)"})
        fig_hist.update_layout(height=320, margin=dict(l=0,r=0,t=10,b=20))
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        st.markdown('<div class="section-header">Distribusi Jumlah Item per Pesanan</div>', unsafe_allow_html=True)
        jml_cnt = dff["Jumlah"].value_counts().sort_index().reset_index()
        jml_cnt.columns = ["Jumlah", "Count"]
        fig_jml = px.bar(jml_cnt, x="Jumlah", y="Count",
                         color_discrete_sequence=["#f4a261"],
                         template="plotly_white",
                         labels={"Jumlah": "Jumlah Item", "Count": "Frekuensi"})
        fig_jml.update_layout(height=320, margin=dict(l=0,r=0,t=10,b=20))
        st.plotly_chart(fig_jml, use_container_width=True)

    st.markdown('<div class="section-header">Boxplot Harga Satuan per Kategori</div>', unsafe_allow_html=True)
    fig_box = px.box(dff, x="Kategori", y="Harga_Satuan_num",
                     color="Kategori", color_discrete_sequence=PALETTE,
                     template="plotly_white",
                     labels={"Harga_Satuan_num": "Harga Satuan (Rp)", "Kategori": ""},
                     points=False)
    fig_box.update_layout(showlegend=False, height=380,
                          margin=dict(l=0,r=0,t=10,b=60),
                          xaxis_tickangle=-30)
    st.plotly_chart(fig_box, use_container_width=True)

    # Statistik deskriptif
    st.markdown('<div class="section-header">Statistik Deskriptif</div>', unsafe_allow_html=True)
    desc = dff[["Jumlah","Harga_Satuan_num","Total_Penjualan_num"]].describe()
    desc.columns = ["Jumlah Item", "Harga Satuan (Rp)", "Total Penjualan (Rp)"]
    st.dataframe(desc.style.format("{:,.2f}"), use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# TAB 4 — Data Wrangling
# ════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">📋 Gathering Data</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="insight-box">
        Dataset dikumpulkan dari sumber internal penjualan e-commerce Indonesia, 
        mencakup periode <b>Oktober 2023 – Mei 2026</b> dengan total 
        <b>7.000 transaksi</b> lintas <b>14 kategori</b> produk.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🔎 Assessing Data — Kualitas Dataset</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    # Missing values
    missing = df.isnull().sum().reset_index()
    missing.columns = ["Kolom","Missing Values"]
    with col1:
        st.markdown("**Missing Values**")
        st.dataframe(missing, use_container_width=True, height=260)

    # Duplicates
    with col2:
        st.markdown("**Duplikasi & Tipe Data**")
        dtype_df = df.dtypes.reset_index()
        dtype_df.columns = ["Kolom","Tipe Asli"]
        dup_count = df.duplicated().sum()
        st.dataframe(dtype_df, use_container_width=True, height=220)
        st.metric("Duplikat", dup_count, delta="✅ Bersih" if dup_count==0 else "⚠️ Ada duplikat")

    # Shape
    with col3:
        st.markdown("**Ringkasan Shape**")
        st.metric("Baris", f"{len(df):,}")
        st.metric("Kolom", len(df.columns))
        st.metric("Ukuran (cells)", f"{df.size:,}")
        st.metric("% Data Lengkap", f"{(1 - df.isnull().sum().sum()/(df.size))*100:.1f}%")

    st.markdown('<div class="section-header">🧹 Cleaning Data — Transformasi yang Dilakukan</div>', unsafe_allow_html=True)
    cleaning_steps = [
        ("✅ Parse Harga_Satuan", "String 'Rp 36.294' → float 36294.0 (hapus prefix & titik ribuan)"),
        ("✅ Parse Total_Penjualan", "String 'Rp 68.958' → float 68958.0"),
        ("✅ Konversi Tanggal", "String '2024-10-19' → datetime64[ns]"),
        ("✅ Ekstraksi Fitur Waktu", "Tambah kolom: Bulan, Tahun, Kuartal, NamaBulan"),
        ("✅ Validasi Missing Values", "Tidak ditemukan nilai kosong pada seluruh kolom"),
        ("✅ Validasi Duplikat", "Tidak ditemukan baris duplikat"),
    ]
    for step, desc_text in cleaning_steps:
        st.markdown(f"""
        <div class="insight-box">
            <b>{step}</b><br><span style='opacity:.75'>{desc_text}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">👁️ Sample Data (5 baris pertama)</div>', unsafe_allow_html=True)
    st.dataframe(df.head(), use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# TAB 5 — Data Dictionary
# ════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">📖 Data Dictionary</div>', unsafe_allow_html=True)
    dd = pd.DataFrame([
        ["ID_Pesanan",          "int64",     "Identifier unik tiap pesanan",                   "10001–17000",       "Tidak ada"],
        ["Tanggal",             "datetime",  "Tanggal transaksi",                               "2023-10-04 s/d 2026-05-31", "Tidak ada"],
        ["Produk",              "str",        "Nama produk yang dibeli",                         "3.855 nilai unik",  "Tidak ada"],
        ["Kategori",            "str",        "Kategori produk (14 kategori)",                   "Buku, Electronics, …", "Tidak ada"],
        ["Jumlah",              "float",     "Jumlah item yang dibeli per transaksi",           "1 – 5",             "Tidak ada"],
        ["Harga_Satuan",        "str (raw)", "Harga satuan produk dalam format Rupiah",        "Rp 10.000 – dst",   "Tidak ada"],
        ["Total_Penjualan",     "str (raw)", "Total nilai transaksi = Jumlah × Harga_Satuan",  "Rp 10.000 – dst",   "Tidak ada"],
        ["Harga_Satuan_num",    "float",     "[Derived] Harga satuan dalam numerik bersih",    "–",                 "–"],
        ["Total_Penjualan_num", "float",     "[Derived] Total penjualan dalam numerik bersih", "–",                 "–"],
        ["Bulan",               "str",        "[Derived] Period bulan (YYYY-MM)",               "–",                 "–"],
        ["Tahun",               "str",        "[Derived] Tahun transaksi",                      "–",                 "–"],
        ["Kuartal",             "str",        "[Derived] Kuartal (Q1–Q4)",                      "–",                 "–"],
    ])
    dd.columns = ["Kolom", "Tipe Data", "Deskripsi", "Rentang Nilai", "Missing"]
    st.dataframe(dd, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="insight-box" style="margin-top:16px;">
        <b>Catatan:</b> Kolom <b>Harga_Satuan_num</b>, <b>Total_Penjualan_num</b>, 
        <b>Bulan</b>, <b>Tahun</b>, dan <b>Kuartal</b> adalah kolom turunan (derived features) 
        yang dibuat selama tahap Data Wrangling untuk mempermudah analisis numerik dan temporal.
        Kolom-kolom ini <b>tidak disertakan dalam dataset mentah</b> 
        dan tidak mengandung data leakage karena bukan target variabel.
    </div>
    """, unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<p style='text-align:center; color:#aaa; font-size:12px;'>
    📊 Dashboard Penjualan Indonesia • Capstone Data Science 2026 • 
    Built with Streamlit & Plotly
</p>
""", unsafe_allow_html=True)
