# ================================
# 1) MONTAR DRIVE
# ================================
# from google.colab import drive
# drive.mount('/content/drive', force_remount=True)

# ================================
# 2) IMPORTS
# ================================
import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
)

import xgboost as xgb

# ================================
# 3) RUTAS EN DRIVE
# ================================
BASE_DIR = "/content/drive/MyDrive/Kraken/ML"  # <-- AJUSTA ESTO SI USAS OTRA CARPETA

DATASET_PATH   = os.path.join(BASE_DIR, "signals_dataset.parquet")
FEATURES_PATH  = os.path.join(BASE_DIR, "features_list.json")
MODEL_PATH     = os.path.join(BASE_DIR, "model_meta.json")
THRESHOLD_PATH = os.path.join(BASE_DIR, "threshold_meta.json")

print("Dataset path   :", DATASET_PATH)
print("Features path  :", FEATURES_PATH)
print("Model path     :", MODEL_PATH)
print("Threshold path :", THRESHOLD_PATH)

# ================================
# 4) CARGAR DATASET BASE
# ================================
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"No se encontró {DATASET_PATH}")

df = pd.read_parquet(DATASET_PATH)
print("Dataset cargado:", df.shape)

# Orden temporal (muy importante en trading)
if "dt" in df.columns:
    df["dt"] = pd.to_datetime(df["dt"], utc=True)
    df = df.sort_values(["dt", "symbol"])
elif "open_time" in df.columns:
    df = df.sort_values(["open_time", "symbol"])

df = df.reset_index(drop=True)

# ================================
# 5) COMPROBAR QUE y EXISTE Y ESTÁ LIMPIO
# ================================
if "y" not in df.columns:
    raise ValueError("El dataset no tiene columna 'y' después del merge con la simulación.")

df = df.dropna(subset=["y"])
df = df[df["y"].isin([0, 1])].copy()
df["y"] = df["y"].astype(int)

print("Dataset con labels limpios:", df.shape)
print("Distribución de clases (y):")
print(df["y"].value_counts(normalize=True))

# ================================
# 6) CARGAR / DEFINIR FEATURES
# ================================
if os.path.exists(FEATURES_PATH):
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        features = json.load(f)
    print("Features cargadas desde JSON:", len(features))
elif False:  # fallback desactivado
    drop_cols = {
        "symbol","side","open_time","dt","year",
        "entry_price","tp_price","sl_price",
        "y","outcome","hold_bars","rr_tp","sl_atr_mult",
        "symbol_binance","tipo","outcome_sim","open_time_ms",
    }
    features = [c for c in df.columns if c not in drop_cols]
    with open(FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted(features), f, indent=2)
    print("Features generadas y guardadas:", len(features))

# Filtrar a las que realmente existan en el df
features = [c for c in features if c in df.columns]
print("Features finales utilizadas:", len(features))

# Quitar filas con NaNs en las features
df = df.dropna(subset=features)
df = df.reset_index(drop=True)
print("Dataset tras quitar NaNs en features:", df.shape)

# ================================
# 7) SPLIT TEMPORAL 80% / 20%
# ================================
n = len(df)
cut = int(n * 0.8)
df_train = df.iloc[:cut].copy()
df_valid = df.iloc[cut:].copy()

print("Train shape:", df_train.shape)
print("Valid shape:", df_valid.shape)

X_train = df_train[features].values
y_train = df_train["y"].values.astype(int)

X_valid = df_valid[features].values
y_valid = df_valid["y"].values.astype(int)

# ================================
# 8) AJUSTE DE CLASE DESBALANCEADA
# ================================
pos_frac = df_train["y"].mean()
neg_frac = 1.0 - pos_frac

if pos_frac == 0:
    raise ValueError("No hay positivos en el train. Revisa cómo generaste las señales / merge con simulaciones.")

scale_pos_weight = neg_frac / pos_frac
print(f"Ratio positivos train: {pos_frac:.4f}  → scale_pos_weight ≈ {scale_pos_weight:.2f}")

# ================================
# 9) DEFINIR Y ENTRENAR MODELO XGBOOST
# ================================
params = {
    "n_estimators": 400,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",     # si activas GPU en Colab: usa "gpu_hist"
    "scale_pos_weight": scale_pos_weight,
}

model = xgb.XGBClassifier(**params)

eval_set = [(X_train, y_train), (X_valid, y_valid)]
model.fit(
    X_train,
    y_train,
    eval_set=eval_set,
    verbose=False,
)

# ================================
# 10) MÉTRICAS CON THRESHOLD=0.5
# ================================
y_prob = model.predict_proba(X_valid)[:, 1]
y_pred_05 = (y_prob >= 0.5).astype(int)

acc = accuracy_score(y_valid, y_pred_05)
f1  = f1_score(y_valid, y_pred_05)
try:
    auc = roc_auc_score(y_valid, y_prob)
except Exception:
    auc = float("nan")

print("\n=== MÉTRICAS CON THRESHOLD = 0.5 ===")
print("Accuracy:", round(acc, 4))
print("F1      :", round(f1, 4))
print("AUC     :", round(auc, 4))
print("Matriz de confusión:\n", confusion_matrix(y_valid, y_pred_05))
print("\nReporte de clasificación:\n", classification_report(y_valid, y_pred_05, digits=4))

# ================================
# 11) BUSCAR MEJOR THRESHOLD POR F1
# ================================
prec, rec, thr = precision_recall_curve(y_valid, y_prob)
f1_scores = 2 * (prec * rec) / (prec + rec + 1e-9)

best_idx = np.nanargmax(f1_scores)
best_thr = thr[best_idx] if best_idx < len(thr) else 0.5
best_f1  = f1_scores[best_idx]

print("\n=== THRESHOLD ÓPTIMO SEGÚN F1 ===")
print("Mejor threshold:", round(float(best_thr), 4))
print("Mejor F1       :", round(float(best_f1), 4))

# ================================
# 12) FEATURE IMPORTANCE (RÁPIDO)
# ================================
booster = model.get_booster()
score = booster.get_score(importance_type="gain")  # "weight", "gain", "cover", etc.

feat_importances = sorted(score.items(), key=lambda x: x[1], reverse=True)
print("\nTop 20 features por 'gain':")
for name, val in feat_importances[:20]:
    print(f"{name}: {val:.4f}")

# ================================
# 13) GUARDAR MODELO Y THRESHOLD
# ================================
booster.save_model(MODEL_PATH)
with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
    json.dump({"threshold": float(best_thr)}, f, indent=2)

print("\nModelo guardado en:", MODEL_PATH)
print("Threshold guardado en:", THRESHOLD_PATH)
print("\n✅ Entrenamiento completo. Modelo + threshold actualizados usando outcomes simulados (TP/SL).")