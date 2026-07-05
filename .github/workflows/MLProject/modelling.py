"""
modelling.py (versi untuk MLflow Project / CI)
Proyek Akhir MSML - syonna
Kriteria 3: Workflow CI

Perbedaan dengan modelling.py di Membangun_model:
- Tracking URI menggunakan folder lokal `mlruns` di dalam runner CI
  (tidak bergantung pada server MLflow lokal), supaya bisa jalan otomatis
  di GitHub Actions tanpa environment tambahan.
"""

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ----------------------------------------------------
# 1. Load Data Hasil Preprocessing
# ----------------------------------------------------
train_df = pd.read_csv("namadataset_preprocessing/train_preprocessing.csv")
test_df = pd.read_csv("namadataset_preprocessing/test_preprocessing.csv")

X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]
X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

# ----------------------------------------------------
# 2. Setup MLflow Autolog
# ----------------------------------------------------
# Catatan: saat dijalankan lewat `mlflow run`, MLflow Projects sudah
# membuat & mengaktifkan run-nya sendiri (via env var MLFLOW_RUN_ID),
# jadi di sini kita TIDAK memanggil mlflow.start_run()/set_experiment()
# secara manual agar tidak konflik dengan run context tersebut.
mlflow.autolog()

# ----------------------------------------------------
# 3. Training Model
# ----------------------------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-score  : {f1:.4f}")

print("Training via MLflow Project selesai.")
