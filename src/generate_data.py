import os
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from datetime import datetime, timedelta

def generate_dummy_data():
    """
    Menghasilkan 1000 record data operasional mesin utama kapal yang realistis.
    Termasuk data kondisi Normal dan kondisi Anomali (sekitar 15%).
    """
    # Menentukan direktori data secara dinamis
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, 'engine_data.csv')

    print(f"Memulai pembuatan data dummy di: {file_path}")

    # Set seed untuk reproduktibilitas
    np.random.seed(42)

    n_records = 1000
    start_time = datetime(2025, 1, 1, 8, 0, 0)
    timestamps = [start_time + timedelta(minutes=i) for i in range(n_records)]

    # Generate data normal
    # RPM berkisar antara 800 - 900 RPM
    rpm = 850 + np.random.normal(0, 15, n_records)
    
    # Engine Load (%) berkorelasi dengan RPM
    engine_load = (rpm / 1000) * 82 + np.random.normal(0, 2, n_records)
    engine_load = np.clip(engine_load, 60, 95)
    
    # Torque (Nm) berkorelasi dengan Engine Load
    torque = engine_load * 6.2 + np.random.normal(0, 8, n_records)
    
    # Flow Rate (liter/hour) berkorelasi dengan Engine Load
    flow_rate = engine_load * 1.6 + np.random.normal(0, 2, n_records)
    
    # Exhaust Temperature (C) berkorelasi dengan Load & Flow Rate
    exhaust_temp = 100 + engine_load * 3.1 + (flow_rate - 100) * 0.4 + np.random.normal(0, 4, n_records)

    # Membuat DataFrame dasar
    df = pd.DataFrame({
        'timestamp': [t.strftime('%Y-%m-%d %H:%M:%S') for t in timestamps],
        'flow_rate': np.round(flow_rate, 2),
        'torque': np.round(torque, 2),
        'rpm': np.round(rpm, 2),
        'engine_load': np.round(engine_load, 2),
        'exhaust_temp': np.round(exhaust_temp, 2),
        'status': 'Normal'
    })

    # Menyisipkan anomali pada 150 record acak (~15%)
    anomaly_indices = np.random.choice(range(n_records), size=150, replace=False)

    for idx in anomaly_indices:
        anomaly_type = np.random.choice([1, 2, 3])
        
        if anomaly_type == 1:
            # Tipe 1: Temperatur Gas Buang Sangat Tinggi (Masalah cooling/exhaust)
            df.loc[idx, 'exhaust_temp'] = np.round(df.loc[idx, 'exhaust_temp'] + np.random.uniform(60, 100), 2)
        elif anomaly_type == 2:
            # Tipe 2: Aliran Bahan Bakar Sangat Tinggi (Kebocoran/Ketidakefisienan pembakaran)
            df.loc[idx, 'flow_rate'] = np.round(df.loc[idx, 'flow_rate'] + np.random.uniform(40, 70), 2)
            df.loc[idx, 'exhaust_temp'] = np.round(df.loc[idx, 'exhaust_temp'] + np.random.uniform(20, 40), 2)
        elif anomaly_type == 3:
            # Tipe 3: Torsi & Load Overload secara tidak wajar pada RPM tertentu
            df.loc[idx, 'torque'] = np.round(df.loc[idx, 'torque'] + np.random.uniform(90, 150), 2)
            df.loc[idx, 'engine_load'] = np.round(df.loc[idx, 'engine_load'] + np.random.uniform(10, 20), 2)

        df.loc[idx, 'status'] = 'Anomali'

    # Menyimpan ke file CSV
    df.to_csv(file_path, index=False)
    print(f"Data dummy berhasil dibuat dengan total {len(df)} record!")
    print(df['status'].value_counts())

if __name__ == '__main__':
    generate_dummy_data()
