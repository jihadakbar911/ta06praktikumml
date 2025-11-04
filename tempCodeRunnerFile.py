import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import LabelBinarizer
from sklearn.tree import plot_tree
import joblib

print("--- Memulai Proses Pelatihan Model Penguin ---")

# 1. Muat Dataset
# Kita tidak perlu CSV, kita muat langsung dari library seaborn
print("Memuat dataset 'penguins'...")
file_path = 'penguins_dataset_mentah.csv'
df = pd.read_csv(file_path)

# 2. Pra-pemrosesan Data
print("Membersihkan data...")
# Dataset ini bersih, tapi ada beberapa nilai hilang (NaN)
# Cara termudah dan teraman adalah membuang baris yang memiliki data hilang
df = df.dropna()

# 3. Persiapan Data untuk Model
# Pisahkan fitur (X) dan target (y)
target = 'species'
y = df[target]
X = df.drop(target, axis=1)

# Lakukan One-Hot Encoding pada fitur kategorikal ('island' dan 'sex')
X = pd.get_dummies(X, columns=['island', 'sex'], drop_first=True)

# Simpan urutan kolom ini! Sangat penting untuk app.py
MODEL_COLUMNS = X.columns.tolist()
print("\n--- Urutan Kolom Fitur (PENTING UNTUK APP.PY) ---")
print(MODEL_COLUMNS)

# Membagi data (70% latih, 30% uji)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 4. Melatih Model Random Forest
print("\nMelatih model Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)

# --- MULAI EVALUASI MODEL (SESUAI PERMINTAAN ANDA) ---

# Poin 1: Hasil Training (Akurasi)
train_accuracy = rf_model.score(X_train, y_train)
test_accuracy = rf_model.score(X_test, y_test)
print(f"\n--- Poin 1: Hasil Training & Testing ---")
print(f"Akurasi Data Training: {train_accuracy * 100:.2f}%")
print(f"Akurasi Data Testing: {test_accuracy * 100:.2f}%")

# Lakukan prediksi pada data UJI
predictions = rf_model.predict(X_test)
y_probs = rf_model.predict_proba(X_test) # Probabilitas untuk ROC/AUC

# Poin 2: Classification Report
print("\n--- Poin 2: Classification Report (Data Testing) ---")
print(classification_report(y_test, predictions))

# Poin 3: Confusion Matrix
print("\n--- Poin 3: Confusion Matrix (Data Testing) ---")
cm = confusion_matrix(y_test, predictions)
print(cm)

# Visualisasi Heatmap Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=rf_model.classes_, yticklabels=rf_model.classes_)
plt.xlabel('Label Prediksi')
plt.ylabel('Label Sebenarnya')
plt.title('Heatmap Confusion Matrix - Penguins')
plt.savefig('penguin_confusion_matrix.png')
print("Visualisasi Confusion Matrix disimpan sebagai 'penguin_confusion_matrix.png'")

# Poin 4: ROC dan AUC (Untuk Multiclass)
print("\n--- Poin 4: ROC dan AUC (Data Testing) ---")
# Kita harus menggunakan 'One-vs-Rest' (OvR) untuk multiclass
roc_auc = roc_auc_score(y_test, y_probs, multi_class='ovr')
print(f"Skor AUC (One-vs-Rest): {roc_auc:.4f}")

# Visualisasi Kurva ROC untuk setiap kelas
lb = LabelBinarizer().fit(y_train)
y_test_bin = lb.transform(y_test)
n_classes = len(lb.classes_)

plt.figure(figsize=(10, 8))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_probs[:, i])
    roc_auc_class = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'Kelas {lb.classes_[i]} (AUC = {roc_auc_class:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Tebakan Acak')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Kurva ROC Multiclass (One-vs-Rest)')
plt.legend(loc="lower right")
plt.savefig('penguin_roc_auc_curve.png')
print("Visualisasi Kurva ROC disimpan sebagai 'penguin_roc_auc_curve.png'")

# Poin 5: Visualisasi 1 Pohon (Kompromi untuk Random Forest)
print("\n--- Poin 5: Visualisasi 1 Pohon (dari 100) ---")
tree_to_plot = rf_model.estimators_[0] # Ambil pohon pertama
plt.figure(figsize=(20, 12))
plot_tree(tree_to_plot, 
          feature_names=X.columns, 
          class_names=rf_model.classes_, 
          filled=True, 
          rounded=True, 
          max_depth=3, # Dibatasi 3 level agar BISA DIBACA
          fontsize=10)
plt.title("Contoh Visualisasi 1 Pohon dari Random Forest (Dibatasi max_depth=3)")
plt.savefig('penguin_tree_sample.png')
print("Visualisasi 1 pohon disimpan sebagai 'penguin_tree_sample.png'")

# Poin 6: Visualisasi Feature Importance
print("\n--- Poin 6: Visualisasi Feature Importance ---")
importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Fitur': X.columns,
    'Pentingnya': importances
}).sort_values(by='Pentingnya', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='Pentingnya', y='Fitur', data=feature_importance_df, palette='viridis')
plt.title('Peringkat Pentingnya Fitur (Model Penguin)')
plt.xlabel('Nilai Pentingnya')
plt.ylabel('Fitur')
plt.tight_layout()
plt.savefig('penguin_feature_importance.png')
print("Visualisasi Feature Importance disimpan sebagai 'penguin_feature_importance.png'")

# 7. Menyimpan Model
print("\nMenyimpan model ke 'random_forest_penguin_model.joblib'...")
joblib.dump(rf_model, 'random_forest_penguin_model.joblib')

print("\n--- Proses Selesai ---")