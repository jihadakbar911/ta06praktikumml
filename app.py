import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

# Muat model Random Forest PENGUIN
try:
    model = joblib.load("random_forest_penguin_model.joblib")
    print("Model penguin berhasil dimuat.")
except Exception as e:
    print(f"Error: Tidak dapat memuat model. Pastikan file 'random_forest_penguin_model.joblib' ada. Error: {e}")
    model = None

# Ini adalah urutan kolom DARI SKRIP PELATIHAN
# ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g', 'island_Dream', 'island_Torgersen', 'sex_Male']
MODEL_COLUMNS = [
    'bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g', 
    'island_Dream', 'island_Torgersen', 'sex_Male'
]


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', prediction_text='Error: Model tidak dapat dimuat.')

    try:
        # 1. Buat dictionary kosong untuk menampung data
        data = {}

        # 2. Ambil data numerik dari form
        data['bill_length_mm'] = float(request.form['bill_length_mm'])
        data['bill_depth_mm'] = float(request.form['bill_depth_mm'])
        data['flipper_length_mm'] = float(request.form['flipper_length_mm']) # Meskipun integer, float lebih aman
        data['body_mass_g'] = float(request.form['body_mass_g']) # Sama

        # 3. Tangani data kategorikal (One-Hot Encoding manual)
        island = request.form['island']
        sex = request.form['sex']

        # Basisnya adalah 'island_Biscoe' (jika keduanya 0)
        data['island_Dream'] = 1 if island == 'Dream' else 0
        data['island_Torgersen'] = 1 if island == 'Torgersen' else 0
        
        # Basisnya adalah 'sex_Female' (jika 0)
        data['sex_Male'] = 1 if sex == 'Male' else 0

        # 4. Buat DataFrame dengan urutan kolom yang benar
        input_df = pd.DataFrame([data])
        # Re-index untuk memastikan urutan kolom 100% sama dengan saat pelatihan
        input_df = input_df.reindex(columns=MODEL_COLUMNS, fill_value=0)

        # 5. Lakukan prediksi
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)

        # 6. Format hasil
        species = prediction[0]
        probability = np.max(prediction_proba) * 100
        result_text = f"Prediksi Spesies: {species}"
        result_detail = f"Tingkat Keyakinan: {probability:.2f}%"

        return render_template('index.html', 
                               prediction_text=result_text,
                               prediction_detail=result_detail)

    except Exception as e:
        print(f"Error pada saat prediksi: {e}")
        return render_template('index.html', prediction_text=f"Error: Input tidak valid. Pastikan semua terisi. ({e})")

if __name__ == "__main__":
    app.run(debug=True)