import os
import glob
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np

# ============================================================
#   DEFINISI THRESHOLD MULTI-PARAMETER
#
#   Threshold dihitung secara ADAPTIF dari percentile 5–95
#   seluruh dataset saat process_and_combine_logs() dijalankan.
#   Dict ini di-populate otomatis; nilai awal adalah fallback
#   untuk keperluan import dashboard sebelum data ada.
#
#   Anomali = salah satu parameter di luar rentang [lower, upper].
# ============================================================
THRESHOLDS = {
    'speed_through_water': {
        'label': 'Speed Through Water',
        'unit':  'kn',
        'lower': 0.0,
        'upper': 99.0,
    },
    'me_supply_flow': {
        'label': 'ME Supply Flow',
        'unit':  'L/h',
        'lower': 0.0,
        'upper': 9999.0,
    },
    'me_return_flow': {
        'label': 'ME Return Flow',
        'unit':  'L/h',
        'lower': 0.0,
        'upper': 9999.0,
    },
    'me_supply_temp': {
        'label': 'ME Supply Temperature',
        'unit':  'C',
        'lower': 0.0,
        'upper': 999.0,
    },
    'me_return_temp': {
        'label': 'ME Return Temperature',
        'unit':  'C',
        'lower': 0.0,
        'upper': 999.0,
    },
    'me_nox_emission': {
        'label': 'ME NOx Emission',
        'unit':  'g/kWh',
        'lower': 0.0,
        'upper': 999.0,
    },
}

# Percentile yang digunakan untuk menentukan batas normal
_LOWER_PCT = 5    # batas bawah: 5th percentile
_UPPER_PCT = 95   # batas atas : 95th percentile


def compute_thresholds_from_df(df: pd.DataFrame) -> None:
    """
    Hitung threshold secara adaptif dari percentile 5–95 seluruh
    dataset, lalu update dict THRESHOLDS global secara in-place.
    Threshold ini kemudian digunakan untuk labeling dan juga
    ditampilkan di dashboard.
    """
    global THRESHOLDS
    for col in THRESHOLDS:
        if col not in df.columns:
            continue
        lower = round(float(np.percentile(df[col].dropna(), _LOWER_PCT)), 3)
        upper = round(float(np.percentile(df[col].dropna(), _UPPER_PCT)), 3)
        THRESHOLDS[col]['lower'] = lower
        THRESHOLDS[col]['upper'] = upper


def is_anomaly_by_threshold(row) -> bool:
    """
    Mengembalikan True jika salah satu parameter berada di luar
    rentang [lower, upper] threshold yang telah ditetapkan.
    """
    for col, t in THRESHOLDS.items():
        val = row.get(col, None)
        if val is None:
            continue
        if val < t['lower'] or val > t['upper']:
            return True
    return False


def process_and_combine_logs():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    output_path = os.path.join(data_dir, 'engine_data.csv')

    # Menemukan semua file log utama sesuai daftar yang diminta user
    requested_filenames = [
        "log_2025-08-11_00-00-00.csv",
        "log_2025-08-12_00-00-00.csv",
        "log_2025-08-13_00-00-00.csv",
        "log_2025-08-14_00-00-00.csv",
        "log_2025-08-15_00-00-00.csv",
        "log_2025-08-16_00-00-00.csv",
        "log_2025-08-17_00-00-00.csv",
        "log_2025-08-18_00-00-00.csv",
        "log_2025-08-19_00-00-00.csv",
    ]
    log_files = [os.path.join(data_dir, f) for f in requested_filenames if os.path.exists(os.path.join(data_dir, f))]

    if not log_files:
        print("Error: Tidak ada file log yang cocok di direktori data.")
        return

    combined_dfs = []

    print("Mulai membaca dan menggabungkan log data...")
    for file_path in log_files:
        print(f"Membaca {os.path.basename(file_path)}...")
        # Gunakan low_memory=False untuk menghindari peringatan tipe data campuran
        df = pd.read_csv(file_path, low_memory=False)

        # Cari nama kolom yang tepat karena kadang ada encoding/karakter khusus
        col_time = 'Time'
        col_supply_flow = [c for c in df.columns if 'ME supply V Flow' in c][0]
        col_supply_temp = [c for c in df.columns if 'ME supply Temp' in c or 'ME supply  Temp' in c][0]
        col_return_flow = [c for c in df.columns if 'ME return V Flow' in c][0]
        col_return_temp = [c for c in df.columns if 'ME return Temp' in c or 'ME return  Temp' in c][0]
        col_stw = [c for c in df.columns if 'Speed through water' in c][0]
        col_nox = [c for c in df.columns if 'ME NOx Emission' in c][0]

        # Ekstrak kolom target
        sub_df = pd.DataFrame({
            'timestamp': df[col_time],
            'me_supply_flow': pd.to_numeric(df[col_supply_flow], errors='coerce').fillna(0.0),
            'me_supply_temp': pd.to_numeric(df[col_supply_temp], errors='coerce').fillna(30.0),
            'me_return_flow': pd.to_numeric(df[col_return_flow], errors='coerce').fillna(0.0),
            'me_return_temp': pd.to_numeric(df[col_return_temp], errors='coerce').fillna(30.0),
            'speed_through_water': pd.to_numeric(df[col_stw], errors='coerce').fillna(0.0),
            'me_nox_emission': pd.to_numeric(df[col_nox], errors='coerce').fillna(0.0),
        })

        combined_dfs.append(sub_df)

    df_all = pd.concat(combined_dfs, ignore_index=True)
    df_all = df_all.dropna().reset_index(drop=True)
    print(f"Total baris tergabung: {len(df_all)}")

    # ============================================================
    #   FILTER DATA: hanya gunakan tanggal 10 sampai 20
    # ============================================================
    df_all['timestamp'] = pd.to_datetime(df_all['timestamp'], errors='coerce')
    df_all = df_all.dropna(subset=['timestamp']).reset_index(drop=True)

    mask_date = (df_all['timestamp'].dt.day >= 10) & (df_all['timestamp'].dt.day <= 20)
    df_filtered = df_all[mask_date].reset_index(drop=True)
    print(f"Baris setelah filter tanggal 10-20: {len(df_filtered)}")

    if len(df_filtered) == 0:
        print("Peringatan: Tidak ada data pada tanggal 10-20. Menggunakan seluruh data.")
        df_filtered = df_all.copy()

    # ============================================================
    #   HITUNG THRESHOLD ADAPTIF (percentile 5–95 seluruh data)
    #   lalu lakukan labeling anomali.
    # ============================================================
    compute_thresholds_from_df(df_filtered)

    print("\n=== Threshold Adaptif (P5–P95) ===")
    for col, t in THRESHOLDS.items():
        print(f"  {t['label']:30s}: [{t['lower']} – {t['upper']}] {t['unit']}")
    print()

    df_filtered['status'] = 'Normal'
    anomaly_mask = df_filtered.apply(is_anomaly_by_threshold, axis=1)
    df_filtered.loc[anomaly_mask, 'status'] = 'Anomali'

    # Kembalikan kolom timestamp ke string untuk kompatibilitas CSV
    df_filtered['timestamp'] = df_filtered['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')

    # Menyimpan dataset akhir
    df_filtered.to_csv(output_path, index=False)
    print(f"Dataset berhasil disiapkan dan disimpan ke: {output_path}")
    print(df_filtered['status'].value_counts())
    print("\n=== Threshold yang Digunakan ===")
    for col, t in THRESHOLDS.items():
        print(f"  {t['label']:30s}: [{t['lower']} - {t['upper']}] {t['unit']}")


if __name__ == '__main__':
    process_and_combine_logs()
