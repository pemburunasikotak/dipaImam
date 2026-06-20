import os
import sys
import argparse
# pyrefly: ignore [missing-import]
import joblib
import pandas as pd

# Menambahkan direktori src ke path Python untuk import lokal
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.append(src_dir)

def load_resources():
    """
    Memuat model dan scaler yang telah disimpan di folder model.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'model', 'rf_model.pkl')
    scaler_path = os.path.join(base_dir, 'model', 'scaler.pkl')

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("Error: File model/rf_model.pkl atau model/scaler.pkl tidak ditemukan!")
        print("Harap jalankan training model terlebih dahulu dengan perintah:")
        print("  python src/train.py")
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def predict_emission(me_supply_flow, me_supply_temp, me_return_flow, me_return_temp, speed_through_water):
    """
    Memprediksi status emisi berdasarkan 5 parameter masukan dengan menyertakan fitur hasil engineering.
    """
    model, scaler = load_resources()

    # Hitung fitur hasil engineering
    net_fuel_consumption = me_supply_flow - me_return_flow
    temp_difference = me_return_temp - me_supply_temp

    # Membuat DataFrame input dengan seluruh 7 fitur
    feature_names = [
        'me_supply_flow', 'me_supply_temp', 'me_return_flow', 'me_return_temp', 
        'speed_through_water', 'net_fuel_consumption', 'temp_difference'
    ]
    input_df = pd.DataFrame([[
        me_supply_flow, me_supply_temp, me_return_flow, me_return_temp, 
        speed_through_water, net_fuel_consumption, temp_difference
    ]], columns=feature_names)

    # Normalisasi data input menggunakan scaler yang telah dimuat
    input_scaled = scaler.transform(input_df)

    # Melakukan prediksi status
    pred_code = model.predict(input_scaled)[0]
    
    # Mapping output label
    status = "Anomali" if pred_code == 1 else "Normal"
    return status

def main():
    parser = argparse.ArgumentParser(description="Deteksi Anomali Emisi Gas Buang Kapal (ME Supply/Return/Speed)")
    # Argument utama
    parser.add_argument('--me_supply_flow', type=float, help='ME supply V Flow [l/h]')
    parser.add_argument('--me_supply_temp', type=float, help='ME supply Temp [C]')
    parser.add_argument('--me_return_flow', type=float, help='ME return V Flow [l/h]')
    parser.add_argument('--me_return_temp', type=float, help='ME return Temp [C]')
    parser.add_argument('--speed_through_water', type=float, help='Speed through water [kn]')
    
    # Argument alias/lama dari README untuk kompatibilitas
    parser.add_argument('--flow_rate', type=float, help='Alias untuk me_supply_flow')
    parser.add_argument('--exhaust_temp', type=float, help='Alias untuk me_supply_temp')
    parser.add_argument('--rpm', type=float, help='Alias untuk me_return_flow')
    parser.add_argument('--engine_load', type=float, help='Alias untuk me_return_temp')
    parser.add_argument('--torque', type=float, help='Alias untuk speed_through_water')

    args = parser.parse_args()

    # Mapping parameter dari argument utama atau alias
    me_supply_flow = args.me_supply_flow if args.me_supply_flow is not None else args.flow_rate
    me_supply_temp = args.me_supply_temp if args.me_supply_temp is not None else args.exhaust_temp
    me_return_flow = args.me_return_flow if args.me_return_flow is not None else args.rpm
    me_return_temp = args.me_return_temp if args.me_return_temp is not None else args.engine_load
    speed_through_water = args.speed_through_water if args.speed_through_water is not None else args.torque

    # Jika salah satu parameter tidak disediakan di CLI, gunakan input interaktif
    if any(v is None for v in [me_supply_flow, me_supply_temp, me_return_flow, me_return_temp, speed_through_water]):
        print("--- Mode Input Interaktif Deteksi Anomali Emisi (ME Flow, Temp & Speed) ---")
        try:
            me_supply_flow = float(input("Masukkan ME supply V Flow (l/h)    : "))
            me_supply_temp = float(input("Masukkan ME supply Temp (C)        : "))
            me_return_flow = float(input("Masukkan ME return V Flow (l/h)    : "))
            me_return_temp = float(input("Masukkan ME return Temp (C)        : "))
            speed_through_water = float(input("Masukkan Speed through water (kn)  : "))
        except ValueError:
            print("Error: Input harus berupa nilai numerik/angka.")
            sys.exit(1)

    # Jalankan prediksi
    status = predict_emission(me_supply_flow, me_supply_temp, me_return_flow, me_return_temp, speed_through_water)
    print("\n------------------------------")
    print(f"Hasil Analisis Emisi Gas Buang:")
    print(f"Status : {status}")
    print("------------------------------")

if __name__ == '__main__':
    main()
