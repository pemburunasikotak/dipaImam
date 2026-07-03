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
                xticklabels=['Normal', 'Anomali'], 
                yticklabels=['Normal', 'Anomali'],
                cbar=True, annot_kws={"size": 14})
    
    plt.title('Confusion Matrix - Deteksi Anomali Emisi Kapal', fontsize=14, pad=15)
    plt.ylabel('Aktual (Actual Status)', fontsize=12)
    plt.xlabel('Prediksi (Predicted Status)', fontsize=12)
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
    plt.xlabel('Tingkat Kepentingan (Importance Score)', fontsize=12)
    plt.ylabel('Fitur Operasional', fontsize=12)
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
                    
    plt.title('Metrik Klasifikasi Akhir (Testing Set)', fontsize=14, pad=15)
    plt.ylabel('Skor Persentase (%)', fontsize=12)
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
    rects2 = ax.bar(x + width/2, anomaly_counts, width, label='Anomali', color='#d62728')
    
    ax.set_ylabel('Jumlah Sampel (Baris Data)', fontsize=12)
    ax.set_title('Perbandingan Jumlah Data Training & Testing\n(dan Distribusi Normal vs Anomali)', fontsize=14, pad=15)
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
                        
    plt.title('Perbandingan Performa Multi-Algoritma Classifier', fontsize=14, pad=15)
    plt.ylabel('Skor Persentase (%)', fontsize=12)
    plt.ylim([0, 115])
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Grafik Perbandingan Algoritma disimpan ke: {save_path}")
    plt.close()



