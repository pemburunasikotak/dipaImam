import matplotlib.pyplot as plt
import numpy as np

folds = [f"Fold {i}" for i in range(1, 11)]
scores = [95.5001, 95.1448, 95.1454, 95.2637, 95.3851, 95.3253, 95.1327, 95.2569, 95.4123, 95.1367]

plt.figure(figsize=(10, 6))
bars = plt.bar(folds, scores, color='#4C72B0')

# Tambahkan label angka di atas setiap bar
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.2f}%", ha='center', va='bottom', fontsize=10)

# Atur batas Y agar perbedaan terlihat jelas
plt.ylim(94.8, 95.8) 
plt.title('F1-Score Comparison per Fold (10-Fold Cross Validation)', pad=20, fontsize=14)
plt.xlabel('Fold', fontsize=12)
plt.ylabel('F1-Score (%)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(rotation=45)
plt.tight_layout()

output_path = '/Users/mbar/Documents/coding/kampus/rendomForesImam/model/kfold_comparison.png'
plt.savefig(output_path, dpi=300)
print(f"Grafik berhasil disimpan di {output_path}")
