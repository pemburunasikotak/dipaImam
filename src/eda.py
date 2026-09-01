import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(df, output_dir):
    """
    Menjalankan Exploratory Data Analysis (EDA) dan menyimpan plot ke output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Heatmap of Features', fontsize=14, pad=15)
    plt.tight_layout()
    corr_path = os.path.join(output_dir, 'correlation_heatmap.png')
    plt.savefig(corr_path, dpi=300)
    plt.close()
    print(f"Heatmap korelasi disimpan di: {corr_path}")
    
    # 2. Data Distribution (Histograms)
    features_to_plot = [col for col in numeric_df.columns if col not in ['status_encoded', 'status']]
    
    # Calculate grid size for subplots
    n_features = len(features_to_plot)
    cols = 3
    rows = (n_features + cols - 1) // cols
    
    plt.figure(figsize=(15, rows * 4))
    for i, feature in enumerate(features_to_plot):
        plt.subplot(rows, cols, i+1)
        sns.histplot(df[feature].dropna(), kde=True, bins=30, color='skyblue')
        plt.title(f'Distribution of {feature}', fontsize=12)
        plt.xlabel(feature)
        plt.ylabel('Count')
    
    plt.tight_layout()
    dist_path = os.path.join(output_dir, 'data_distribution.png')
    plt.savefig(dist_path, dpi=300)
    plt.close()
    print(f"Grafik distribusi data disimpan di: {dist_path}")
    
    # 3. Outlier Analysis (Boxplots)
    plt.figure(figsize=(15, rows * 4))
    for i, feature in enumerate(features_to_plot):
        plt.subplot(rows, cols, i+1)
        # Using status to see distribution difference between normal and anomaly if possible
        if 'status' in df.columns:
            sns.boxplot(x='status', y=feature, data=df, palette='Set2')
        else:
            sns.boxplot(y=feature, data=df, color='lightgreen')
        plt.title(f'Boxplot of {feature}', fontsize=12)
        plt.ylabel(feature)
    
    plt.tight_layout()
    box_path = os.path.join(output_dir, 'outlier_boxplots.png')
    plt.savefig(box_path, dpi=300)
    plt.close()
    print(f"Grafik outlier (boxplot) disimpan di: {box_path}")
    
if __name__ == "__main__":
    from preprocess import ShipEmissionPreprocessor
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'engine_data.csv')
    eda_output_dir = os.path.join(base_dir, 'model', 'eda')
    
    preprocessor = ShipEmissionPreprocessor()
    try:
        df = preprocessor.load_data(data_path)
        
        # Add feature engineering manually for EDA if they are not saved in the raw CSV
        # but preprocess_data does this. So we can just call preprocess_data to get the full df
        _, _, df_raw_features = preprocessor.preprocess_data(df, is_training=False)
        
        # Merge back 'status' if it existed
        if 'status' in df.columns:
            df_raw_features['status'] = df['status']
            
        print("Memulai proses EDA...")
        run_eda(df_raw_features, eda_output_dir)
        print("Proses EDA selesai.")
    except Exception as e:
        print(f"Error saat menjalankan EDA: {e}")
