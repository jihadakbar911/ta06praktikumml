import seaborn as sns
import pandas as pd

print("Memuat dataset 'penguins' dari library seaborn...")

# Muat dataset
df = sns.load_dataset('penguins')

# Tentukan nama file
nama_file = 'penguins_dataset_mentah.csv'

# Simpan ke CSV
df.to_csv(nama_file, index=False)

print(f"\nBerhasil!")
print(f"Dataset mentah telah disimpan sebagai: '{nama_file}'")
print(f"Dataset ini memiliki {df.shape[0]} baris dan {df.shape[1]} kolom.")
print("\nSilakan gunakan file CSV ini untuk lampiran laporan Anda.")