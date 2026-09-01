import os
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
# pyrefly: ignore [missing-import]
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix, 
    classification_report,
    roc_curve,
    auc,
    roc_auc_score
)

def evaluate_model(y_true, y_pred, y_prob=None):
    """
    Menghitung dan menampilkan metrik evaluasi model:
    Accuracy, Precision, Recall, F1 Score, AUC, dan Confusion Matrix.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    auc_score = None
    if y_prob is not None:
        auc_score = roc_auc_score(y_true, y_prob)
        
    print("\n" + "="*40)
    print("      HASIL EVALUASI RANDOM FOREST      ")
    print("="*40)
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1 Score  : {f1 * 100:.2f}%")
    if auc_score is not None:
        print(f"ROC AUC   : {auc_score * 100:.2f}%")
    print("-"*40)
    print("Confusion Matrix:")
    print(f"  True Normal (TN): {cm[0][0]}  |  False Anomali (FP): {cm[0][1]}")
    print(f"  False Normal (FN): {cm[1][0]}  |  True Anomali (TP): {cm[1][1]}")
    print("-"*40)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomali'], zero_division=0))
    print("="*40)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc_score,
        'confusion_matrix': cm
    }

def plot_roc_curve(y_true, y_prob, save_path=None):
    """
    Memvisualisasikan ROC Curve dan menghitung AUC.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, pad=15)
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Grafik ROC Curve disimpan ke: {save_path}")
    plt.close()
    return roc_auc

def plot_confusion_matrix(cm, save_path=None):
    """
    Memvisualisasikan Confusion Matrix dalam bentuk Heatmap.
    """
    plt.figure(figsize=(6, 5))
    # Menggunakan palet warna kustom modern
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Anomaly'], 
                yticklabels=['Normal', 'Anomaly'],
                cbar=True, annot_kws={"size": 14})
    
    plt.title('Confusion Matrix - Ship Emission Anomaly Detection', fontsize=14, pad=15)
    plt.ylabel('Actual Status', fontsize=12)
    plt.xlabel('Predicted Status', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Grafik Confusion Matrix disimpan ke: {save_path}")
    plt.close()

def plot_feature_importance(model, feature_names, save_path=None):
    """
    Memvisualisasikan Feature Importance dari model Random Forest.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    plt.figure(figsize=(8, 5))
    # Menggunakan palet warna modern (assign hue to prevent warning)
    sns.barplot(x=sorted_importances, y=sorted_features, hue=sorted_features, palette='viridis', legend=False)
    
    plt.title('Feature Importance - Random Forest Classifier', fontsize=14, pad=15)
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Operational Features', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Grafik Feature Importance disimpan ke: {save_path}")
    plt.close()

def plot_classification_metrics(metrics, save_path=None):
    """
    Memvisualisasikan metrik klasifikasi akhir (Accuracy, Precision, Recall, F1-Score, ROC AUC)
    dalam bentuk bar chart.
    """
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
    values = [
        metrics['accuracy'] * 100,
        metrics['precision'] * 100,
        metrics['recall'] * 100,
        metrics['f1'] * 100,
        metrics['auc'] * 100 if metrics['auc'] is not None else 0.0
    ]
    
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=metric_names, y=values, hue=metric_names, palette='coolwarm', legend=False)
    
    # Tambahkan label angka di atas setiap bar
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f"{height:.2f}%", 
                    (p.get_x() + p.get_width() / 2., height / 2.), 
                    ha='center', va='center', 
                    fontsize=12, fontweight='bold', color='white')
                    
    plt.title('Final Classification Metrics (Testing Set)', fontsize=14, pad=15)
    plt.ylabel('Percentage Score (%)', fontsize=12)
    plt.ylim([0, 110])
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Grafik Metrik Klasifikasi disimpan ke: {save_path}")
    plt.close()

def plot_dataset_split(y_train, y_test, save_path=None):
    """
    Memvisualisasikan perbandingan jumlah data training dan testing beserta
    distribusi status kelas (Normal vs Anomali) di masing-masing split.
    """
    train_normal = (y_train == 0).sum()
    train_anomali = (y_train == 1).sum()
    test_normal = (y_test == 0).sum()
    test_anomali = (y_test == 1).sum()
    
    categories = ['Training Set', 'Testing Set']
    normal_counts = [train_normal, test_normal]
    anomaly_counts = [train_anomali, test_anomali]
    
    x = np.arange(len(categories))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 6))
    rects1 = ax.bar(x - width/2, normal_counts, width, label='Normal', color='#1f77b4')
    rects2 = ax.bar(x + width/2, anomaly_counts, width, label='Anomaly', color='#d62728')
    
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title('Comparison of Training & Testing Data Volume\n(and Normal vs Anomaly Distribution)', fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Tambahkan anotasi teks di atas bar
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:,}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
                        
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Grafik Perbandingan Split disimpan ke: {save_path}")
    plt.close()

def plot_algorithm_comparison(comparison_df, save_path=None):
    """
    Memvisualisasikan perbandingan akurasi, presisi, recall, F1-score, dan ROC AUC
    antar beberapa algoritma model.
    """
    import pandas as pd
    df_melted = pd.melt(comparison_df, id_vars=['Model'], var_name='Metric', value_name='Value')
    
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=df_melted, x='Metric', y='Value', hue='Model', palette='muted')
    
    # Tambahkan anotasi angka di atas bar
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f"{height:.2f}%", 
                        (p.get_x() + p.get_width() / 2., height), 
                        ha='center', va='bottom', 
                        fontsize=9, fontweight='bold',
                        xytext=(0, 3), textcoords='offset points')
                        
    plt.title('Multi-Algorithm Classifier Performance Comparison', fontsize=14, pad=15)
    plt.ylabel('Percentage Score (%)', fontsize=12)
    plt.ylim([0, 115])
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Grafik Perbandingan Algoritma disimpan ke: {save_path}")
    plt.close()

def plot_shap_summary(model, X_data, feature_names, save_path=None):
    """
    Memvisualisasikan SHAP summary plot untuk menjelaskan kontribusi fitur pada keputusan model.
    """
    import shap
    import pandas as pd
    
    # Random Forest menggunakan TreeExplainer
    explainer = shap.TreeExplainer(model)
    
    # Jika data terlalu besar, kita bisa menggunakan sample untuk visualisasi agar lebih cepat
    if len(X_data) > 5000:
        np.random.seed(42)
        indices = np.random.choice(range(len(X_data)), size=5000, replace=False)
        X_sample = X_data[indices]
    else:
        X_sample = X_data

    # Jika X_sample berupa numpy array, ubah menjadi DataFrame agar feature names terlihat
    if isinstance(X_sample, np.ndarray):
        X_sample_df = pd.DataFrame(X_sample, columns=feature_names)
    else:
        X_sample_df = X_sample
        
    shap_values = explainer.shap_values(X_sample_df)
    
    # SHAP returns a list of arrays for classification (one array per class). We want the positive class (anomali)
    if isinstance(shap_values, list):
        shap_values_to_plot = shap_values[1]
    else:
        shap_values_to_plot = shap_values

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_to_plot, X_sample_df, plot_type="dot", show=False)
    
    # Title and styling
    plt.title('SHAP Summary Plot - Feature Contributions', fontsize=14, pad=15)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Grafik SHAP Summary disimpan ke: {save_path}")
    plt.close()

def plot_grid_search_results(grid_search, save_path=None):
    """
    Memvisualisasikan hasil GridSearchCV (hyperparameter tuning).
    Menampilkan rata-rata skor (F1) untuk setiap kombinasi parameter dalam bentuk bar chart.
    """
    import pandas as pd
    
    results = pd.DataFrame(grid_search.cv_results_)
    
    # Ambil kolom parameter yang digunakan
    param_cols = [c for c in results.columns if c.startswith('param_')]
    
    # Buat nama label untuk setiap kombinasi
    labels = []
    for index, row in results.iterrows():
        label_parts = []
        for col in param_cols:
            param_name = col.replace('param_', '')
            val = row[col]
            label_parts.append(f"{param_name}={val}")
        labels.append("\n".join(label_parts)) # Gunakan newline agar tidak terlalu panjang
        
    scores = results['mean_test_score']
    
    # Urutkan berdasarkan skor
    sorted_indices = np.argsort(scores)
    sorted_labels = [labels[i] for i in sorted_indices]
    sorted_scores = scores.iloc[sorted_indices]
    
    plt.figure(figsize=(10, max(6, len(labels) * 0.6)))
    # Gunakan sns.barplot tanpa warning (assign y to hue and set legend=False)
    ax = sns.barplot(x=sorted_scores, y=sorted_labels, hue=sorted_labels, palette='viridis', legend=False)
    
    plt.title('GridSearchCV Results - F1 Score for Hyperparameter Combinations', fontsize=14, pad=15)
    plt.xlabel('Mean Test F1-Score', fontsize=12)
    plt.ylabel('Hyperparameter Combinations', fontsize=12)
    
    # Set limit agar perbedaan skor lebih terlihat
    min_score = min(sorted_scores)
    max_score = max(sorted_scores)
    padding = (max_score - min_score) * 0.1
    if padding == 0:
        padding = 0.05
    plt.xlim([max(0, min_score - padding), min(1.0, max_score + padding * 2)])
    
    # Tambahkan angka skor pada bar
    for index, value in enumerate(sorted_scores):
        plt.text(value + (padding * 0.1), index, f'{value:.4f}', va='center', fontweight='bold')
        
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Grafik Hasil GridSearchCV disimpan ke: {save_path}")
    plt.close()

