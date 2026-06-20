import os
import sys
# pyrefly: ignore [missing-import]
import streamlit as st
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import plotly.express as px
# pyrefly: ignore [missing-import]
import plotly.graph_objects as go
# pyrefly: ignore [missing-import]
import joblib

# Menambahkan direktori src ke path Python untuk import model/scaler
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_dir = os.path.join(base_dir, 'src')
if src_dir not in sys.path:
    sys.path.append(src_dir)

# Set konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Dashboard Deteksi Anomali Emisi Kapal",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan premium dan modern
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        /* Ubah font utama */
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        /* Main Title styling */
        .main-title {
            background: linear-gradient(135deg, #1E3A8A, #3B82F6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
            font-size: 2.2rem;
            margin-bottom: 5px;
        }
        
        .subtitle {
            color: #6B7280;
            font-size: 1.1rem;
            margin-bottom: 25px;
        }
        
        /* Status Display */
        .status-box {
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            font-weight: 700;
            font-size: 2rem;
            margin: 20px 0;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.08);
            transition: all 0.3s ease;
        }
        
        .status-normal {
            background: linear-gradient(135deg, #D1FAE5, #A7F3D0);
            color: #065F46;
            border: 2px solid #34D399;
        }
        
        .status-anomaly {
            background: linear-gradient(135deg, #FEE2E2, #FCA5A5);
            color: #991B1B;
            border: 2px solid #F87171;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.5); }
            70% { box-shadow: 0 0 0 15px rgba(239, 68, 68, 0); }
            100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
        }
        
        /* Metric Card styling */
        .metric-card {
            background-color: #FFFFFF;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
            border-left: 5px solid #3B82F6;
            margin-bottom: 15px;
        }
    </style>
""", unsafe_allow_html=True)

# Path File Resources
model_path = os.path.join(base_dir, 'model', 'rf_model.pkl')
scaler_path = os.path.join(base_dir, 'model', 'scaler.pkl')
data_path = os.path.join(base_dir, 'data', 'engine_data.csv')

# Fungsi memuat resources dengan cache agar performa dashboard optimal
def load_ml_resources():
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler
    return None, None

def load_dataset():
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

model, scaler = load_ml_resources()
df = load_dataset()

# Header Dashboard
st.markdown("<div class='main-title'>🚢 Dashboard Monitoring Emisi Gas Buang Kapal</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Sistem Deteksi Anomali Berdasarkan Parameter Aliran & Temperatur Main Engine (Random Forest)</div>", unsafe_allow_html=True)

# Peringatan jika Model atau Data belum siap
if model is None or scaler is None or df is None:
    st.warning("⚠️ Resources proyek belum lengkap. Anda perlu memproses log data dan melatih model terlebih dahulu.")
    st.info("Jalankan perintah berikut di terminal Anda untuk memproses data dan melatih model secara otomatis:")
    st.code("python src/train.py", language="bash")
    st.stop()

# --- SIDEBAR INPUT ---
st.sidebar.header("🔌 Parameter Input Main Engine")
st.sidebar.write("Sesuaikan nilai di bawah untuk mensimulasikan kondisi mesin kapal:")

me_supply_flow = st.sidebar.slider(
    "ME Supply V Flow (l/h)",
    min_value=0.0,
    max_value=3000.0,
    value=1700.0,
    step=10.0,
    help="Laju aliran bahan bakar yang masuk ke Main Engine"
)

me_supply_temp = st.sidebar.slider(
    "ME Supply Temp (°C)",
    min_value=20.0,
    max_value=120.0,
    value=80.0,
    step=0.5,
    help="Temperatur bahan bakar yang masuk ke Main Engine"
)

me_return_flow = st.sidebar.slider(
    "ME Return V Flow (l/h)",
    min_value=0.0,
    max_value=2000.0,
    value=700.0,
    step=10.0,
    help="Laju aliran bahan bakar yang kembali dari Main Engine"
)

me_return_temp = st.sidebar.slider(
    "ME Return Temp (°C)",
    min_value=20.0,
    max_value=130.0,
    value=84.0,
    step=0.5,
    help="Temperatur bahan bakar yang kembali dari Main Engine"
)

speed_through_water = st.sidebar.slider(
    "Speed Through Water (kn)",
    min_value=0.0,
    max_value=25.0,
    value=12.0,
    step=0.1,
    help="Kecepatan kapal relatif terhadap air"
)

# Tombol Prediksi di Sidebar
predict_button = st.sidebar.button("🔍 Deteksi Status Emisi", use_container_width=True)

# --- PANEL UTAMA ---
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("📊 Hasil Deteksi")
    
    # State untuk hasil prediksi
    if predict_button:
        # Hitung fitur hasil engineering
        net_fuel_consumption = me_supply_flow - me_return_flow
        temp_difference = me_return_temp - me_supply_temp
        
        # Format input data dengan seluruh 7 fitur
        feature_names = [
            'me_supply_flow', 'me_supply_temp', 'me_return_flow', 'me_return_temp', 
            'speed_through_water', 'net_fuel_consumption', 'temp_difference'
        ]
        input_df = pd.DataFrame([[
            me_supply_flow, me_supply_temp, me_return_flow, me_return_temp, 
            speed_through_water, net_fuel_consumption, temp_difference
        ]], columns=feature_names)
        
        # Scaling input
        input_scaled = scaler.transform(input_df)
        
        # Prediksi status
        pred_code = model.predict(input_scaled)[0]
        pred_prob = model.predict_proba(input_scaled)[0]
        
        status = "Anomali" if pred_code == 1 else "Normal"
        confidence = pred_prob[pred_code] * 100
        
        # Tampilkan status dengan style sesuai hasil
        if status == "Normal":
            st.markdown(f"""
                <div class="status-box status-normal">
                    🟢 Status: NORMAL<br>
                    <span style="font-size: 1rem; font-weight: normal;">Probabilitas: {confidence:.2f}%</span>
                </div>
            """, unsafe_allow_html=True)
            st.success("Kondisi emisi gas buang kapal berada dalam batas operasional wajar.")
        else:
            st.markdown(f"""
                <div class="status-box status-anomaly">
                    🔴 Status: ANOMALI<br>
                    <span style="font-size: 1rem; font-weight: normal;">Probabilitas: {confidence:.2f}%</span>
                </div>
            """, unsafe_allow_html=True)
            st.error("Terdeteksi anomali pada parameter operasional/emisi gas buang kapal! Periksa kebocoran atau masalah suhu mesin.")
            
        # Tampilkan parameter input yang aktif
        st.markdown("##### Parameter Diuji:")
        metrics_html = f"""
        <div class="metric-card">
            <strong>ME Supply Flow:</strong> {me_supply_flow} l/h<br>
            <strong>ME Supply Temp:</strong> {me_supply_temp} °C<br>
            <strong>ME Return Flow:</strong> {me_return_flow} l/h<br>
            <strong>ME Return Temp:</strong> {me_return_temp} °C<br>
            <strong>Speed Through Water:</strong> {speed_through_water} kn
        </div>
        """
        st.markdown(metrics_html, unsafe_allow_html=True)
    else:
        st.info("Silakan sesuaikan parameter pada sidebar dan klik tombol **'Deteksi Status Emisi'** untuk menganalisis kondisi mesin.")

    # Distribusi Data Normal vs Anomali
    st.subheader("🍰 Distribusi Status Dataset")
    status_counts = df['status'].value_counts()
    fig_pie = px.pie(
        values=status_counts.values,
        names=status_counts.index,
        color=status_counts.index,
        color_discrete_map={'Normal': '#10B981', 'Anomali': '#EF4444'},
        hole=0.4
    )
    fig_pie.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=250)
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    st.subheader("📈 Analisis Grafik Tren Waktu (Dataset)")
    
    # Dropdown untuk memilih visualisasi tren
    selected_metric = st.selectbox(
        "Pilih Parameter Operasional:",
        options=["me_supply_flow", "me_supply_temp", "me_return_flow", "me_return_temp", "speed_through_water"],
        format_func=lambda x: {
            "me_supply_flow": "ME Supply V Flow (Aliran Supply)",
            "me_supply_temp": "ME Supply Temp (Suhu Supply)",
            "me_return_flow": "ME Return V Flow (Aliran Return)",
            "me_return_temp": "ME Return Temp (Suhu Return)",
            "speed_through_water": "Speed Through Water (Kecepatan)"
        }[x]
    )

    # Menyiapkan warna grafik
    color_map = {
        "me_supply_flow": "#3B82F6",
        "me_supply_temp": "#EF4444",
        "me_return_flow": "#10B981",
        "me_return_temp": "#F59E0B",
        "speed_through_water": "#8B5CF6"
    }

    # Plot time series menggunakan Plotly
    fig_line = px.line(
        df,
        x=df.index, # Menggunakan index sebagai representasi waktu/timestamp urutan
        y=selected_metric,
        title=f"Grafik Tren Operasional - {selected_metric.upper()}",
        color_discrete_sequence=[color_map[selected_metric]]
    )
    
    # Highlight Anomali pada grafik
    anomaly_df = df[df['status'] == 'Anomali']
    if not anomaly_df.empty:
        fig_line.add_trace(
            go.Scatter(
                x=anomaly_df.index,
                y=anomaly_df[selected_metric],
                mode='markers',
                name='Terdeteksi Anomali',
                marker=dict(color='red', size=8, symbol='x')
            )
        )

    fig_line.update_layout(
        xaxis_title="Urutan Record (Waktu)",
        yaxis_title=selected_metric.upper(),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=400
    )
    st.plotly_chart(fig_line, use_container_width=True)

    # Boxplot sebaran fitur terhadap status
    st.subheader("📦 Distribusi Nilai Parameter Berdasarkan Status")
    
    fig_box = px.box(
        df,
        x="status",
        y=selected_metric,
        color="status",
        color_discrete_map={'Normal': '#10B981', 'Anomali': '#EF4444'},
        points="all",
        title=f"Analisis Boxplot - Perbandingan {selected_metric.upper()}"
    )
    fig_box.update_layout(template="plotly_white", height=320)
    st.plotly_chart(fig_box, use_container_width=True)

# Tampilan Data Explorer di bagian bawah
st.markdown("---")
st.subheader("📋 Data Explorer (Dataset Operasional Kapal)")
st.dataframe(df.head(20), use_container_width=True)
