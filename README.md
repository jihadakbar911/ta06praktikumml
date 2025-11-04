## Heart Attack Risk - Random Forest Pipeline (No Notebook)

### 1) Install Dependencies

```bash
pip install -r requirements.txt
```

### 2) Train, EDA, and Export Artifacts

```bash
python train_rf.py
```

This will:
- Run EDA and save plots to `outputs/`
- Train two Random Forest models (A: unconstrained, B: pruned)
- Save evaluation (classification reports, confusion matrices, ROC/AUC)
- Visualize one tree from Model B and feature importances
- Save the best model pipeline to `models/best_random_forest_pipeline.joblib`
- Save `models/schema.json` for the Flask form

### 3) Run the Flask App

```bash
python app.py
```

Open `http://127.0.0.1:5000` and submit the form to get a prediction.


