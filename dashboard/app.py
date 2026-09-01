import os
import sys
# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import plotly.graph_objects as go
# pyrefly: ignore [missing-import]
import joblib

# ── Path setup ────────────────────────────────────────────────────────────────
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_dir  = os.path.join(base_dir, 'src')
if src_dir not in sys.path:
    sys.path.append(src_dir)

# pyrefly: ignore [missing-import]
from process_logs import THRESHOLDS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Ship Emission Anomaly Monitor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0F172A !important;
    color: #E2E8F0 !important;
}

/* Streamlit dark mode adjustments */
[data-testid="stAppViewContainer"] { background-color: #0F172A; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%);
    border-right: 1px solid #334155;
}
[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 50%, #0E4D92 100%);
    border: 1px solid rgba(59,130,246,0.3);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(59,130,246,0.25), transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 1.75rem; font-weight: 700; color: #F8FAFC;
    margin: 0 0 6px 0; position: relative;
}
.hero-sub { font-size: 0.88rem; color: #94A3B8; margin: 0; position: relative; }

/* KPI cards */
.kpi-card {
    background: linear-gradient(135deg, #1E293B, #0F172A);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 22px 20px;
    text-align: center;
    transition: border-color 0.2s, transform 0.15s;
}
.kpi-card:hover { border-color: #3B82F6; transform: translateY(-2px); }
.kpi-value { font-size: 2rem; font-weight: 700; line-height: 1.1; }
.kpi-label { font-size: 0.7rem; color: #64748B; margin-top: 6px;
             letter-spacing: 0.08em; text-transform: uppercase; }

/* Status boxes */
.status-box {
    padding: 26px 20px; border-radius: 14px; text-align: center;
    font-weight: 700; font-size: 1.55rem; margin: 14px 0;
    transition: all 0.3s ease;
}
.status-normal {
    background: linear-gradient(135deg, rgba(5,46,22,0.7), rgba(6,95,70,0.6));
    color: #34D399; border: 1px solid rgba(16,185,129,0.4);
}
.status-anomaly {
    background: linear-gradient(135deg, rgba(69,10,10,0.7), rgba(153,27,27,0.6));
    color: #F87171; border: 1px solid rgba(239,68,68,0.4);
    animation: pulse 2.5s infinite;
}
@keyframes pulse {
    0%   { box-shadow: 0 0 0 0 rgba(239,68,68,0.45); }
    70%  { box-shadow: 0 0 0 14px rgba(239,68,68,0); }
    100% { box-shadow: 0 0 0 0 rgba(239,68,68,0); }
}

/* Section title */
.section-title {
    font-size: 1rem; font-weight: 600; color: #E2E8F0;
    border-left: 3px solid #3B82F6; padding-left: 10px;
    margin: 18px 0 12px;
}

/* Parameter table */
.param-table { width:100%; border-collapse:collapse; font-size:0.88rem; }
.param-table th {
    background: linear-gradient(90deg,#1E40AF,#2563EB);
    color:#fff; padding:10px 14px; text-align:left; font-weight:600;
}
.param-table td { padding:9px 14px; border-bottom:1px solid #1E293B; color:#CBD5E1; }
.param-table tr:nth-child(even) td { background:#0F172A; }
.param-table tr:hover td { background:#1E293B; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg,#2563EB,#1D4ED8);
    color: white !important; border: none; border-radius: 10px;
    font-weight: 600; font-size: 0.95rem;
    transition: all 0.2s; padding: 10px 18px; width: 100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg,#1D4ED8,#1E40AF);
    box-shadow: 0 4px 18px rgba(37,99,235,0.5);
    transform: translateY(-1px);
}

/* Slider & select labels */
div[data-testid="stSlider"] > label,
div[data-testid="stSelectbox"] > label { color: #94A3B8 !important; font-size:0.82rem !important; }

/* Chart container subtle border */
[data-testid="stPlotlyChart"] {
    border-radius: 12px;
    border: 1px solid #1E293B;
    overflow: hidden;
}
</style>
""", unsafe_allow_html=True)

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH  = os.path.join(base_dir, 'model', 'rf_model.pkl')
SCALER_PATH = os.path.join(base_dir, 'model', 'scaler.pkl')
DATA_PATH   = os.path.join(base_dir, 'data', 'engine_data.csv')
SAMPLE_SIZE = 5_000

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)
    return None, None


@st.cache_data(show_spinner="⏳ Memuat dataset…")
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH, parse_dates=['timestamp'])


@st.cache_data(show_spinner=False)
def get_sample(n: int = SAMPLE_SIZE):
    df = load_data()
    if df is None or len(df) <= n:
        return df
    grps = []
    for _, grp in df.groupby('status'):
        frac = len(grp) / len(df)
        grps.append(grp.sample(n=max(1, int(n * frac)), random_state=42))
    return pd.concat(grps).sort_values('timestamp').reset_index(drop=True)


# ── Load ──────────────────────────────────────────────────────────────────────
model, scaler = load_model()
df_full       = load_data()

if model is None or scaler is None or df_full is None:
    st.error("⚠️ Resources belum lengkap. Proses data & latih model terlebih dahulu.")
    st.code("python3 src/train.py", language="bash")
    st.stop()

df_sample     = get_sample()

TOTAL_ROWS    = len(df_full)
ANOMALY_COUNT = int((df_full['status'] == 'Anomali').sum())
NORMAL_COUNT  = TOTAL_ROWS - ANOMALY_COUNT
ANOMALY_RATE  = ANOMALY_COUNT / TOTAL_ROWS * 100

METRIC_OPTIONS = {
    "me_supply_flow"      : "ME Supply Flow (L/h)",
    "me_supply_temp"      : "ME Supply Temp (°C)",
    "me_return_flow"      : "ME Return Flow (L/h)",
    "me_return_temp"      : "ME Return Temp (°C)",
    "speed_through_water" : "Speed Through Water (kn)",
    "me_nox_emission"     : "NOx Emission (g/kWh)",
}
METRIC_COLORS = {
    "me_supply_flow"      : "#3B82F6",
    "me_supply_temp"      : "#EF4444",
    "me_return_flow"      : "#10B981",
    "me_return_temp"      : "#F59E0B",
    "speed_through_water" : "#8B5CF6",
    "me_nox_emission"     : "#EC4899",
}
DARK_LAYOUT = dict(
    template      = "plotly_dark",
    paper_bgcolor = "rgba(0,0,0,0)",
    plot_bgcolor  = "rgba(15,23,42,0.6)",
    font_color    = "#94A3B8",
    margin        = dict(t=40, b=30, l=10, r=10),
)

# ═══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🚢 Kontrol Simulasi")
    st.markdown("<hr style='border-color:#334155;margin:6px 0 14px'>", unsafe_allow_html=True)
    st.markdown("**Parameter Input Main Engine**")

    me_supply_flow = st.slider(
        "ME Supply Flow (L/h)", 0.0, 5000.0, 3200.0, 10.0,
        help="Laju aliran bahan bakar ke ME")
    me_supply_temp = st.slider(
        "ME Supply Temp (°C)", 80.0, 160.0, 130.0, 0.5,
        help="Suhu bahan bakar ke ME")
    me_return_flow = st.slider(
        "ME Return Flow (L/h)", 0.0, 4000.0, 2250.0, 10.0,
        help="Laju aliran kembali dari ME")
    me_return_temp = st.slider(
        "ME Return Temp (°C)", 80.0, 160.0, 125.0, 0.5,
        help="Suhu bahan bakar kembali dari ME")
    speed_through_water = st.slider(
        "Speed Through Water (kn)", 0.0, 25.0, 12.6, 0.1,
        help="Kecepatan kapal terhadap air")
    me_nox_emission = st.slider(
        "NOx Emission (g/kWh)", 0.0, 25.0, 10.0, 0.1,
        help="Emisi NOx Main Engine")

    predict_btn = st.button("🔍 Deteksi Status Emisi", use_container_width=True)

    st.markdown("<hr style='border-color:#334155;margin:14px 0'>", unsafe_allow_html=True)
    st.markdown("**📏 Threshold Referensi**")
    for _, t in THRESHOLDS.items():
        st.markdown(
            f"<small style='color:#64748B'>{t['label']}</small><br>"
            f"<code style='background:#1E293B;color:#38BDF8;"
            f"padding:2px 7px;border-radius:4px;font-size:0.8rem'>"
            f"{t['lower']} – {t['upper']} {t['unit']}</code>",
            unsafe_allow_html=True,
        )
        st.markdown("")

# ═══════════════════════════════════════════════════════════════════════════
#  HERO BANNER
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <div class="hero-title">🚢 Ship Emission Anomaly Monitor</div>
  <div class="hero-sub">
    Sistem Deteksi Anomali Parameter Operasional Main Engine &nbsp;·&nbsp; Random Forest Classifier
  </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
#  KPI STRIP
# ═══════════════════════════════════════════════════════════════════════════
k1, k2, k3, k4 = st.columns(4)
for col, value, label, color in [
    (k1, f"{TOTAL_ROWS:,}",       "TOTAL RECORD",  "#38BDF8"),
    (k2, f"{NORMAL_COUNT:,}",     "NORMAL",         "#34D399"),
    (k3, f"{ANOMALY_COUNT:,}",    "ANOMALI",        "#F87171"),
    (k4, f"{ANOMALY_RATE:.1f}%",  "ANOMALI RATE",  "#FBBF24"),
]:
    col.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-value" style="color:{color}">{value}</div>'
        f'<div class="kpi-label">{label}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.markdown("")

# ═══════════════════════════════════════════════════════════════════════════
#  ROW 1 — Deteksi realtime + Pie
# ═══════════════════════════════════════════════════════════════════════════
det_col, pie_col = st.columns([1, 1])

with det_col:
    st.markdown("<div class='section-title'>Hasil Deteksi Realtime</div>", unsafe_allow_html=True)

    if predict_btn:
        net_fuel  = me_supply_flow - me_return_flow
        temp_diff = me_return_temp - me_supply_temp

        feat_names = [
            'me_supply_flow', 'me_supply_temp', 'me_return_flow',
            'me_return_temp', 'speed_through_water',
            'net_fuel_consumption', 'temp_difference',
        ]
        inp = pd.DataFrame(
            [[me_supply_flow, me_supply_temp, me_return_flow,
              me_return_temp, speed_through_water, net_fuel, temp_diff]],
            columns=feat_names,
        )
        inp_scaled = scaler.transform(inp)
        pred_code  = model.predict(inp_scaled)[0]
        pred_prob  = model.predict_proba(inp_scaled)[0]
        status     = "Anomali" if pred_code == 1 else "Normal"
        confidence = pred_prob[pred_code] * 100

        if status == "Normal":
            st.markdown(
                f'<div class="status-box status-normal">'
                f'🟢 NORMAL<br>'
                f'<span style="font-size:.88rem;font-weight:400">Probabilitas: {confidence:.1f}%</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.success("Kondisi emisi berada dalam rentang operasional normal.")
        else:
            st.markdown(
                f'<div class="status-box status-anomaly">'
                f'🔴 ANOMALI<br>'
                f'<span style="font-size:.88rem;font-weight:400">Probabilitas: {confidence:.1f}%</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.error("Terdeteksi anomali! Periksa kebocoran atau ketidaknormalan suhu/aliran.")

        # Per-parameter threshold check
        st.markdown("**Status Parameter vs Threshold:**")
        param_vals = {
            'me_supply_flow'      : me_supply_flow,
            'me_supply_temp'      : me_supply_temp,
            'me_return_flow'      : me_return_flow,
            'me_return_temp'      : me_return_temp,
            'speed_through_water' : speed_through_water,
            'me_nox_emission'     : me_nox_emission,
        }
        for col_key, t in THRESHOLDS.items():
            val = param_vals.get(col_key)
            if val is None:
                continue
            ok  = t['lower'] <= val <= t['upper']
            ico = "✅" if ok else "⚠️"
            clr = "#34D399" if ok else "#F87171"
            st.markdown(
                f"<small style='color:{clr}'>{ico} {t['label']}: "
                f"<b>{val} {t['unit']}</b> [{t['lower']}–{t['upper']}]</small>",
                unsafe_allow_html=True,
            )
    else:
        st.info("Sesuaikan parameter di sidebar, lalu klik **'Deteksi Status Emisi'**.")

with pie_col:
    st.markdown("<div class='section-title'>Distribusi Status Dataset</div>", unsafe_allow_html=True)
    sc = df_full['status'].value_counts()
    fig_pie = go.Figure(go.Pie(
        labels=sc.index.tolist(),
        values=sc.values.tolist(),
        hole=0.54,
        marker=dict(
            colors=["#34D399" if l == "Normal" else "#F87171" for l in sc.index],
            line=dict(color="#0F172A", width=2),
        ),
        textfont=dict(color="#E2E8F0", size=13),
    ))
    fig_pie.update_layout(
        **DARK_LAYOUT, height=310,
        legend=dict(orientation="h", y=-0.08, font=dict(color="#94A3B8")),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
#  ROW 2 — Metric selector + Charts
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("<hr style='border-color:#1E293B;margin:20px 0 14px'>", unsafe_allow_html=True)
st.markdown("<div class='section-title'>📈 Analisis Tren & Distribusi Parameter</div>",
            unsafe_allow_html=True)

ctrl, _ = st.columns([1, 3])
with ctrl:
    selected_metric = st.selectbox(
        "Pilih Parameter:",
        options=list(METRIC_OPTIONS.keys()),
        format_func=lambda x: METRIC_OPTIONS[x],
        label_visibility="collapsed",
    )

chart_color = METRIC_COLORS[selected_metric]

tc1, tc2 = st.columns(2)

# ── Time-series scatter (WebGL) ───────────────────────────────────────────
with tc1:
    st.markdown(
        f"<p style='color:#475569;font-size:0.75rem;margin:0 0 6px'>"
        f"Sampel {len(df_sample):,} dari {TOTAL_ROWS:,} record</p>",
        unsafe_allow_html=True,
    )
    normal_s  = df_sample[df_sample['status'] == 'Normal']
    anomaly_s = df_sample[df_sample['status'] == 'Anomali']

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scattergl(
        x=normal_s.index, y=normal_s[selected_metric],
        mode='markers', name='Normal',
        marker=dict(color=chart_color, size=3, opacity=0.55),
    ))
    fig_ts.add_trace(go.Scattergl(
        x=anomaly_s.index, y=anomaly_s[selected_metric],
        mode='markers', name='Anomali',
        marker=dict(color='#F87171', size=3.5, opacity=0.75, symbol='x'),
    ))

    t_info = THRESHOLDS.get(selected_metric)
    if t_info:
        for bound in [t_info['lower'], t_info['upper']]:
            fig_ts.add_hline(
                y=bound, line_dash="dash", line_color="#FBBF24", line_width=1.2,
                annotation_text=f"{bound} {t_info['unit']}",
                annotation_font_color="#FBBF24",
                annotation_position="bottom right",
            )

    fig_ts.update_layout(
        **DARK_LAYOUT, height=360,
        xaxis_title="Record Index",
        yaxis_title=METRIC_OPTIONS[selected_metric],
        legend=dict(orientation="h", y=1.08, font=dict(color="#94A3B8")),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

# ── Boxplot ───────────────────────────────────────────────────────────────
with tc2:
    fig_box = go.Figure()
    for label, color in [("Normal", "#34D399"), ("Anomali", "#F87171")]:
        subset = df_sample[df_sample['status'] == label]
        fig_box.add_trace(go.Box(
            y=subset[selected_metric],
            name=label,
            marker_color=color,
            line_color=color,
            boxmean='sd',
            fillcolor=color + "33",
        ))

    t_info = THRESHOLDS.get(selected_metric)
    if t_info:
        for bound in [t_info['lower'], t_info['upper']]:
            fig_box.add_hline(
                y=bound, line_dash="dot", line_color="#FBBF24", line_width=1.2,
            )

    fig_box.update_layout(
        **DARK_LAYOUT, height=360,
        yaxis_title=METRIC_OPTIONS[selected_metric],
        legend=dict(orientation="h", y=1.08, font=dict(color="#94A3B8")),
    )
    st.plotly_chart(fig_box, use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
#  ROW 3 — Threshold table + Data explorer
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("<hr style='border-color:#1E293B;margin:20px 0 14px'>", unsafe_allow_html=True)
tbl_col, exp_col = st.columns([1, 2])

with tbl_col:
    st.markdown("<div class='section-title'>📏 Threshold Operasional</div>", unsafe_allow_html=True)
    rows_html = ""
    for i, (_, t) in enumerate(THRESHOLDS.items()):
        bg = "background:#0F172A;" if i % 2 == 0 else ""
        rows_html += (
            f"<tr style='{bg}'>"
            f"<td>{t['label']}</td>"
            f"<td style='color:#38BDF8'>{t['lower']}</td>"
            f"<td style='color:#38BDF8'>{t['upper']}</td>"
            f"<td style='color:#64748B'>{t['unit']}</td>"
            f"</tr>"
        )
    st.markdown(
        f"<table class='param-table'>"
        f"<thead><tr><th>Parameter</th><th>Lower</th><th>Upper</th><th>Satuan</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table>",
        unsafe_allow_html=True,
    )

with exp_col:
    st.markdown("<div class='section-title'>📋 Data Explorer (20 Record Pertama)</div>",
                unsafe_allow_html=True)

    def style_status(val):
        if val == "Normal":
            return "color:#34D399;font-weight:600"
        return "color:#F87171;font-weight:600"

    preview = df_full.head(20).copy()
    styled  = preview.style.map(style_status, subset=['status'])
    st.dataframe(styled, use_container_width=True, hide_index=True)
