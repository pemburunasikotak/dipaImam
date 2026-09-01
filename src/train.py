import os
import sys
# pyrefly: ignore [missing-import]
import joblib
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV

# Memastikan direktori 'src' berada dalam path Python untuk mengimpor modul lokal
src_dir = os.path.dirname(os.path.abspath(__file__))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from preprocess import ShipEmissionPreprocessor
from evaluation import (
    evaluate_model, 
    plot_confusion_matrix, 
    plot_feature_importance, 
    plot_roc_curve,
    plot_classification_metrics,
    plot_dataset_split,
    plot_algorithm_comparison,
    plot_shap_summary,
    plot_grid_search_results
)

def run_training():
    """
    Fungsi utama untuk melakukan siklus pelatihan model Random Forest secara lengkap.
    """
    # Menentukan direktori dan path file
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'engine_data.csv')
    model_dir = os.path.join(base_dir, 'model')
    model_path = os.path.join(model_dir, 'rf_model.pkl')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    print("=== Memulai Proses Training Model ===")

    # Memproses log data kapal aktual untuk mempersiapkan data latih
    print("Memproses log data kapal aktual...")
    from process_logs import process_and_combine_logs
    process_and_combine_logs()

    # Inisialisasi Preprocessor dan Muat Data
    preprocessor = ShipEmissionPreprocessor(scaler_path=scaler_path)
    df = preprocessor.load_data(data_path)

    # Proses Preprocessing (Cleaning, Labeling, Scaling)
    X_scaled, y, X_raw = preprocessor.preprocess_data(df, is_training=True)

    print("\nMenjalankan Exploratory Data Analysis (EDA)...")
    from eda import run_eda
    eda_output_dir = os.path.join(model_dir, 'eda')
    X_raw_with_status = X_raw.copy()
    if y is not None:
        X_raw_with_status['status'] = y
    run_eda(X_raw_with_status, eda_output_dir)

    # Pembagian Training & Testing Set
    X_train, X_test, y_train, y_test = preprocessor.split_data(X_scaled, y, test_size=0.2, random_state=42)

    print(f"Jumlah sampel training: {X_train.shape[0]}")
    print(f"Jumlah sampel testing : {X_test.shape[0]}")

    # ========================================
    #      HYPERPARAMETER TUNING (Grid Search)
    # ========================================
    print("\n[1/3] Memulai Hyperparameter Tuning (GridSearchCV)...")
    # Menggunakan stratified subset (50.000 sampel) agar Grid Search berjalan cepat
    np.random.seed(42)
    n_samples_tuning = min(50000, len(X_train))
    tuning_indices = np.random.choice(range(len(X_train)), size=n_samples_tuning, replace=False)
    X_train_sub = X_train[tuning_indices]
    y_train_sub = y_train.iloc[tuning_indices]

    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    
    rf_base = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        cv=3,
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train_sub, y_train_sub)
    best_params = grid_search.best_params_
    print(f"Hyperparameters Terbaik: {best_params}")
    
    gs_save_path = os.path.join(model_dir, 'grid_search_results.png')
    plot_grid_search_results(grid_search, save_path=gs_save_path)

    # ========================================
    #      K-FOLD CROSS VALIDATION
    # ========================================
    print("\n[2/3] Memulai K-Fold Cross Validation (10-Fold)...")
    cv_model = RandomForestClassifier(**best_params, random_state=42)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    cv_scores = cross_val_score(cv_model, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1)

    print("\n========================================")
    print("   HASIL 10-FOLD CROSS VALIDATION (F1)")
    print("========================================")
    print(f"  {'Fold':<10} {'F1-Score':>12}")
    print("  " + "-" * 24)
    for i, score in enumerate(cv_scores, start=1):
        print(f"  Fold {i:<5} {score * 100:>11.4f}%")
    print("  " + "-" * 24)
    print(f"  {'Rata-rata':<10} {cv_scores.mean() * 100:>11.4f}%")
    print(f"  {'Std Dev':<10} {cv_scores.std() * 100:>11.4f}%")
    print("========================================\n")

    # ========================================
    #      TRAINING MODEL DENGAN PARAMETER TERBAIK
    # ========================================
    print("\n[3/3] Melatih Model Akhir dengan Hyperparameters Terbaik...")
    final_rf_model = RandomForestClassifier(**best_params, random_state=42)
    final_rf_model.fit(X_train, y_train)

    # Menyimpan model yang sudah dilatih
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(final_rf_model, model_path)
    print(f"Model berhasil disimpan di: {model_path}")

    # Melakukan prediksi pada testing set untuk evaluasi
    y_pred = final_rf_model.predict(X_test)
    y_prob = final_rf_model.predict_proba(X_test)[:, 1]

    # Evaluasi performa model
    print("\n=== EVALUASI RANDOM FOREST (BEST MODEL) ===")
    metrics_rf = evaluate_model(y_test, y_pred, y_prob)

    # ========================================
    #      TRAINING MODEL PEMBANDING (sementara di-hide)
    # ========================================
    # print("\nMelatih Model Pembanding: Decision Tree...")
    # dt_model = DecisionTreeClassifier(random_state=42)
    # dt_model.fit(X_train, y_train)
    # y_pred_dt = dt_model.predict(X_test)
    # y_prob_dt = dt_model.predict_proba(X_test)[:, 1]
    # print("\n=== EVALUASI DECISION TREE ===")
    # metrics_dt = evaluate_model(y_test, y_pred_dt, y_prob_dt)

    # print("\nMelatih Model Pembanding: Logistic Regression...")
    # lr_model = LogisticRegression(max_iter=1000, random_state=42)
    # lr_model.fit(X_train, y_train)
    # y_pred_lr = lr_model.predict(X_test)
    # y_prob_lr = lr_model.predict_proba(X_test)[:, 1]
    # print("\n=== EVALUASI LOGISTIC REGRESSION ===")
    # metrics_lr = evaluate_model(y_test, y_pred_lr, y_prob_lr)

    # # Buat tabel komparatif (sementara di-hide)
    # comparison_data = {
    #     'Model': ['Random Forest', 'Decision Tree', 'Logistic Regression'],
    #     'Accuracy': [metrics_rf['accuracy']*100, metrics_dt['accuracy']*100, metrics_lr['accuracy']*100],
    #     'Precision': [metrics_rf['precision']*100, metrics_dt['precision']*100, metrics_lr['precision']*100],
    #     'Recall': [metrics_rf['recall']*100, metrics_dt['recall']*100, metrics_lr['recall']*100],
    #     'F1-Score': [metrics_rf['f1']*100, metrics_dt['f1']*100, metrics_lr['f1']*100],
    #     'ROC AUC': [metrics_rf['auc']*100, metrics_dt['auc']*100, metrics_lr['auc']*100]
    # }
    # comparison_df = pd.DataFrame(comparison_data)
    # print("\n========================================")
    # print("      TABEL KOMPARASI MULTI-MODEL      ")
    # print("========================================")
    # print(comparison_df.to_string(index=False))
    # print("========================================\n")

    # Membuat dan menyimpan grafik visualisasi evaluasi (hanya Random Forest)
    cm_save_path = os.path.join(model_dir, 'confusion_matrix.png')
    fi_save_path = os.path.join(model_dir, 'feature_importance.png')
    roc_save_path = os.path.join(model_dir, 'roc_curve.png')
    metrics_save_path = os.path.join(model_dir, 'classification_metrics.png')
    split_save_path = os.path.join(model_dir, 'data_split_comparison.png')
    # comparison_save_path = os.path.join(model_dir, 'algorithm_comparison.png')

    print("\nMembuat grafik visualisasi...")
    plot_confusion_matrix(metrics_rf['confusion_matrix'], save_path=cm_save_path)
    plot_feature_importance(final_rf_model, preprocessor.features, save_path=fi_save_path)
    plot_roc_curve(y_test, y_prob, save_path=roc_save_path)
    plot_classification_metrics(metrics_rf, save_path=metrics_save_path)
    plot_dataset_split(y_train, y_test, save_path=split_save_path)
    
    print("\nMembuat grafik SHAP (SHapley Additive exPlanations)...")
    shap_save_path = os.path.join(model_dir, 'shap_summary.png')
    plot_shap_summary(final_rf_model, X_test, preprocessor.features, save_path=shap_save_path)
    
    # plot_algorithm_comparison(comparison_df, save_path=comparison_save_path)

    print("\n=== Proses Training Selesai ===")

if __name__ == '__main__':
    run_training()
