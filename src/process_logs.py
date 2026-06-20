import os
import glob
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np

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
        "log_2025-08-20_00-00-00.csv",
        "log_2025-08-21_00-00-00.csv",
        "log_2025-08-22_00-00-00.csv",
        "log_2025-08-23_00-00-00.csv",
        "log_2025-08-24_00-00-00.csv",
        "log_2025-08-25_00-00-00.csv",
        "log_2025-08-26_00-00-00.csv",
        "log_2025-08-27_00-00-00.csv",
        "log_2025-08-28_00-00-00.csv",
        "log_2025-08-29_00-00-00.csv",
        "log_2025-08-30_00-00-00.csv",
        "log_2025-09-01_00-00-00.csv"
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
        
        # Ekstrak kolom target
        sub_df = pd.DataFrame({
            'timestamp': df[col_time],
            'me_supply_flow': pd.to_numeric(df[col_supply_flow], errors='coerce').fillna(0.0),
            'me_supply_temp': pd.to_numeric(df[col_supply_temp], errors='coerce').fillna(30.0),
            'me_return_flow': pd.to_numeric(df[col_return_flow], errors='coerce').fillna(0.0),
            'me_return_temp': pd.to_numeric(df[col_return_temp], errors='coerce').fillna(30.0),
            'speed_through_water': pd.to_numeric(df[col_stw], errors='coerce').fillna(0.0),
        })
        
        combined_dfs.append(sub_df)
        
    df_all = pd.concat(combined_dfs, ignore_index=True)
    df_all = df_all.dropna().reset_index(drop=True)
    
    n_records = len(df_all)
    print(f"Total baris tergabung: {n_records}")
    
    # Default status adalah Normal
    df_all['status'] = 'Normal'
    
    # Flag sebagai Anomali pada tanggal 19 Agustus jika speed through water di range 4 knot (4.0 s/d 5.0 knot)
    is_aug_19 = df_all['timestamp'].str.contains('2025-08-19', na=False)
    is_speed_4kn = (df_all['speed_through_water'] >= 4.0) & (df_all['speed_through_water'] <= 5.0)
    
    df_all.loc[is_aug_19 & is_speed_4kn, 'status'] = 'Anomali'
    
    # Menyimpan dataset akhir
    df_all.to_csv(output_path, index=False)
    print(f"Dataset berhasil disiapkan dan disimpan ke: {output_path}")
    print(df_all['status'].value_counts())

if __name__ == '__main__':
    process_and_combine_logs()
