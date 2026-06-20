import os
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# pyrefly: ignore [missing-import]
import joblib

class ShipEmissionPreprocessor:
    """
    Kelas untuk menangani seluruh proses preprocessing data emisi gas buang kapal.
    """
    def __init__(self, scaler_path=None):
        self.scaler = StandardScaler()
        self.scaler_path = scaler_path
        # Urutan fitur penting sesuai spesifikasi baru (termasuk speed_through_water dan fitur hasil engineering)
        self.features = [
            'me_supply_flow', 'me_supply_temp', 'me_return_flow', 'me_return_temp', 
            'speed_through_water', 'net_fuel_consumption', 'temp_difference'
        ]

    def load_data(self, file_path):
        """
        Membaca dataset dari file CSV dan menghapus baris dengan nilai kosong (missing values).
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset tidak ditemukan di path: {file_path}")
        
        df = pd.read_csv(file_path)
        # Menghapus data kosong
        df_cleaned = df.dropna()
        print(f"Membaca data: {len(df)} baris. Setelah menghapus data kosong: {len(df_cleaned)} baris.")
        return df_cleaned

    def preprocess_data(self, df, is_training=True):
        """
        Melakukan label encoding untuk status (Normal = 0, Anomali = 1),
        Feature Engineering (net_fuel_consumption dan temp_difference),
        dan melakukan normalisasi (scaling) pada fitur numerik.
        """
        # Salin dataframe untuk menghindari SettingWithCopyWarning
        df_processed = df.copy()
        
        # Feature Engineering nyata (Domain Teknik Mesin Kapal)
        df_processed['net_fuel_consumption'] = df_processed['me_supply_flow'] - df_processed['me_return_flow']
        df_processed['temp_difference'] = df_processed['me_return_temp'] - df_processed['me_supply_temp']
        
        # Label encoding untuk status
        if 'status' in df_processed.columns:
            df_processed['status_encoded'] = df_processed['status'].map({'Normal': 0, 'Anomali': 1})
            y = df_processed['status_encoded']
        else:
            y = None
            
        # Memisahkan fitur numerik
        X = df_processed[self.features]
        
        # Normalisasi data menggunakan StandardScaler
        if is_training:
            X_scaled = self.scaler.fit_transform(X)
            # Simpan scaler agar dapat digunakan kembali pada proses prediksi
            if self.scaler_path:
                os.makedirs(os.path.dirname(self.scaler_path), exist_ok=True)
                joblib.dump(self.scaler, self.scaler_path)
                print(f"Scaler berhasil disimpan ke: {self.scaler_path}")
        else:
            if self.scaler_path and os.path.exists(self.scaler_path):
                self.scaler = joblib.load(self.scaler_path)
                X_scaled = self.scaler.transform(X)
            else:
                # Fallback jika scaler_path tidak ada, gunakan fit_transform
                print("Peringatan: Scaler tidak ditemukan atau tidak ditentukan. Menggunakan fit_transform baru.")
                X_scaled = self.scaler.fit_transform(X)
                
        return X_scaled, y, X

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Membagi dataset menjadi data training dan testing.
        """
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
