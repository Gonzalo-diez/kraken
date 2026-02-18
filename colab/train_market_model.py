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
BASE_DIR = "/content/drive/MyDrive/Kraken/ML"
SIM_PATH = "/content/drive/MyDrive/Kraken/logs/sim_signals_with_outcomes.parquet"

FEATURES_PATH  = os.path.join(BASE_DIR, "features_list_sim.json")
MODEL_PATH     = os.path.join(BASE_DIR, "model_sim_xgb.json")
THRESHOLD_PATH = os.path.join(BASE_DIR, "threshold_sim_meta.json")

print("Sim signals    :", SIM_PATH)
print("Features path  :", FEATURES_PATH)
print("Model path     :", MODEL_PATH)
print("Threshold path :", THRESHOLD_PATH)

# ================================
# 4) CARGAR DATASET DE SIMULACIÓN
# ================================
if not os.path.exists(SIM_PATH):
    raise FileNotFoundError(f"No se encontró {SIM_PATH}")

df = pd.read_parquet(SIM_PATH)
print("Dataset de simulación cargado:", df.shape)
print("Columnas disponibles:", list(df.columns))

# ================================
# 5) FILTRAR OUTCOMES VÁLIDOS Y DEFINIR LABEL
# ================================
df = df[df["outcome_sim"].isin(["TP", "SL"])].copy()
if df.empty:
    raise ValueError("No hay filas con outcome_sim en ['TP', 'SL'].")

df["y"] = (df["outcome_sim"] == "TP").astype(int)

print("Distribución de y (global):")
print(df["y"].value_counts(normalize=True))

# ================================
# 6) ORDEN TEMPORAL
# ================================
if "open_time_ms" in df.columns:
    df = df.sort_values(["open_time_ms", "symbol_binance"])
elif "open_time_iso" in df.columns:
    df["open_time_iso"] = pd.to_datetime(df["open_time_iso"], utc=True)
    df = df.sort_values(["open_time_iso", "symbol_binance"])
else:
    raise ValueError("No existe open_time_ms ni open_time_iso en el dataset.")

df = df.reset_index(drop=True)

# ================================
# 7) FEATURES DERIVADAS IMPORTANTES (SIN FUGA)
# ================================
# (a) Flags de contexto: esto ayuda muchísimo
if "tipo" in df.columns:
    df["is_long"] = (df["tipo"] == "LONG").astype(int)
else:
    df["is_long"] = 0

if "grupo" in df.columns:
    df["is_core"] = (df["grupo"] == "CORE").astype(int)
else:
    df["is_core"] = 0

# (b) Distancias % (evitar precios absolutos: mejor para cross-asset)
required_prices = {"entry_price", "tp_price", "sl_price"}
if required_prices.issubset(df.columns):
    df["tp_dist_pct"] = (df["tp_price"] - df["entry_price"]) / df["entry_price"]
    df["sl_dist_pct"] = (df["entry_price"] - df["sl_price"]) / df["entry_price"]
    if "tipo" in df.columns:
        df.loc[df["tipo"] == "SHORT", "tp_dist_pct"] *= -1
        df.loc[df["tipo"] == "SHORT", "sl_dist_pct"] *= -1
else:
    raise ValueError("Faltan entry_price/tp_price/sl_price para construir tp_dist_pct/sl_dist_pct.")

# ================================
# 8) DEFINIR FEATURES (SIN FUGA DE FUTURO)
# ================================
drop_cols = {
    # IDs / metadata
    "signal_id", "created_at", "par", "symbol_binance", "timeframe",
    "open_time_ms", "open_time_iso", "tipo", "grupo",

    # Labels / outcome
    "outcome_sim", "y",

    # Info futura simulación -> PROHIBIDO
    "bars_to_outcome", "exit_price_sim", "mfe_pct", "mae_pct",

    # Precios absolutos -> NO (usamos distancias pct)
    "entry_price", "tp_price", "sl_price",

    # ⚠️ Importante: esto NO debe ser feature
    "executed",        # decisión del bot, no del mercado
    "max_hold_bars",   # parámetro de simulación, sesga
}

candidate_features = [c for c in df.columns if c not in drop_cols]
features = df[candidate_features].select_dtypes(include=[np.number]).columns.tolist()

if len(features) == 0:
    raise ValueError("No se encontraron features numéricas válidas para entrenar.")

print("Features (pre-filtro NaNs):", len(features))

# ================================
# 9) DIAGNÓSTICO + FILTRO DE FEATURES CON NaNs MASIVOS
# ================================
na_rate = df[features].isna().mean().sort_values(ascending=False)

print("\nTop 15 features con más NaNs:")
print(na_rate.head(15))

NAN_FEATURE_THRESHOLD = 0.95
bad_features = na_rate[na_rate >= NAN_FEATURE_THRESHOLD].index.tolist()

if bad_features:
    print(f"\n🧹 Eliminando {len(bad_features)} features con NaN rate >= {NAN_FEATURE_THRESHOLD}:")
    print(bad_features)

features = [f for f in features if f not in bad_features]

print("\nFeatures (post-filtro NaNs):", len(features))
if len(features) == 0:
    raise ValueError("Te quedaste sin features tras filtrar NaNs. Revisar generación de indicadores.")

# ================================
# 10) LIMPIEZA (NO DROPNA EN FEATURES)
# ================================
df_before = len(df)
df = df.dropna(subset=["y"]).reset_index(drop=True)
df[features] = df[features].replace([np.inf, -np.inf], np.nan)
df_after = len(df)
print(f"\nFilas antes: {df_before}, después (dropna SOLO y): {df_after}")

if df.empty:
    raise ValueError("No quedó data después de filtrar y.")

# ================================
# 11) SPLIT TEMPORAL POR FECHA
# ================================
if "open_time_ms" in df.columns:
    t_cut = df["open_time_ms"].quantile(0.80)
    df_train = df[df["open_time_ms"] <= t_cut].copy()
    df_valid = df[df["open_time_ms"] >  t_cut].copy()
else:
    df["open_time_iso"] = pd.to_datetime(df["open_time_iso"], utc=True)
    t_cut = df["open_time_iso"].quantile(0.80)
    df_train = df[df["open_time_iso"] <= t_cut].copy()
    df_valid = df[df["open_time_iso"] >  t_cut].copy()

print("Train shape:", df_train.shape)
print("Valid shape:", df_valid.shape)

X_train = df_train[features].values
y_train = df_train["y"].values.astype(int)

X_valid = df_valid[features].values
y_valid = df_valid["y"].values.astype(int)

# ================================
# 12) AJUSTE CLASE DESBALANCEADA
# ================================
pos_frac = float(df_train["y"].mean())
neg_frac = 1.0 - pos_frac
if pos_frac <= 0.0 or pos_frac >= 1.0:
    raise ValueError(f"Label extremo en train (pos_frac={pos_frac}). Revisar dataset/split.")

scale_pos_weight = neg_frac / pos_frac
print(f"Ratio positivos train: {pos_frac:.4f} → scale_pos_weight ≈ {scale_pos_weight:.2f}")

# ================================
# 13) ENTRENAR XGBOOST
# ================================
params = {
    "n_estimators": 600,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",   # si usás GPU: "gpu_hist"
    "scale_pos_weight": scale_pos_weight,
}

model = xgb.XGBClassifier(**params)
model.fit(
    X_train, y_train,
    eval_set=[(X_valid, y_valid)],
    verbose=False
)

# ================================
# 14) MÉTRICAS (thr=0.5)
# ================================
y_prob = model.predict_proba(X_valid)[:, 1]
y_pred_05 = (y_prob >= 0.5).astype(int)

# ================================
# EVAL POR TIPO (LONG/SHORT) + TOP-K
# Requiere: df_valid, features, model
# ================================
import numpy as np
from sklearn.metrics import roc_auc_score

# Probabilidades sobre el split valid (aseguramos alineación)
X_valid = df_valid[features].values
y_valid = df_valid["y"].values.astype(int)
y_prob  = model.predict_proba(X_valid)[:, 1]

df_eval = df_valid.copy()
df_eval["y_prob"] = y_prob

def precision_topk(df_sub, k_frac=0.10):
    if df_sub.empty:
        return np.nan, 0
    n = len(df_sub)
    k = max(1, int(np.floor(n * k_frac)))
    top = df_sub.sort_values("y_prob", ascending=False).head(k)
    prec = float((top["y"] == 1).mean())
    return prec, k

def safe_auc(y_true, y_score):
    # AUC requiere al menos una clase de cada tipo
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))

print("\n==============================")
print("EVALUACIÓN POR TIPO (VALID)")
print("==============================")

for tipo in ["LONG", "SHORT"]:
    if "tipo" not in df_eval.columns:
        print("No existe columna 'tipo' en df_valid.")
        break

    df_t = df_eval[df_eval["tipo"] == tipo].copy()

    auc_t = safe_auc(df_t["y"].values.astype(int), df_t["y_prob"].values)
    prec10, k = precision_topk(df_t, k_frac=0.10)
    prec05, k2 = precision_topk(df_t, k_frac=0.05)

    base_rate = float(df_t["y"].mean()) if len(df_t) else np.nan

    print(f"\n--- {tipo} ---")
    print("Rows:", len(df_t))
    print("Base rate (y=TP):", round(base_rate, 4))
    print("AUC:", round(auc_t, 4))
    print(f"Precision TOP 10% (k={k}):", round(prec10, 4))
    print(f"Precision TOP  5% (k={k2}):", round(prec05, 4))

# Global también (por referencia)
auc_all = safe_auc(df_eval["y"].values.astype(int), df_eval["y_prob"].values)
prec10_all, k_all = precision_topk(df_eval, k_frac=0.10)
prec05_all, k2_all = precision_topk(df_eval, k_frac=0.05)
base_all = float(df_eval["y"].mean())

print("\n--- GLOBAL ---")
print("Rows:", len(df_eval))
print("Base rate (y=TP):", round(base_all, 4))
print("AUC:", round(auc_all, 4))
print(f"Precision TOP 10% (k={k_all}):", round(prec10_all, 4))
print(f"Precision TOP  5% (k={k2_all}):", round(prec05_all, 4))

acc = accuracy_score(y_valid, y_pred_05)
f1  = f1_score(y_valid, y_pred_05)
auc = roc_auc_score(y_valid, y_prob) if len(np.unique(y_valid)) > 1 else float("nan")

print("\n=== MÉTRICAS (thr=0.5) ===")
print("Accuracy:", round(acc, 4))
print("F1      :", round(f1, 4))
print("AUC     :", round(float(auc), 4))
print("Confusion:\n", confusion_matrix(y_valid, y_pred_05))
print("\nReporte:\n", classification_report(y_valid, y_pred_05, digits=4))

coverage_05 = float((y_pred_05 == 1).mean())
precision_05 = float(((y_pred_05 == 1) & (y_valid == 1)).sum() / max(1, (y_pred_05 == 1).sum()))
print("\n=== EXTRA (trading-ish) ===")
print("Coverage (pred=TP) @0.5:", round(coverage_05, 4))
print("Precision en pred=TP @0.5:", round(precision_05, 4))

# ================================
# 15) THRESHOLD OPTIMIZADO POR PRECISION OBJETIVO (TRADING)
# ================================
prec, rec, thr = precision_recall_curve(y_valid, y_prob)

# thr tiene len = len(prec)-1
prec_t = prec[:-1]
rec_t  = rec[:-1]

TARGET_PRECISION = 0.80

ok = np.where(prec_t >= TARGET_PRECISION)[0]
if len(ok) > 0:
    best_i = ok[np.argmax(rec_t[ok])]  # max recall cumpliendo precision
    best_thr = float(thr[best_i])
    method = f"precision>= {TARGET_PRECISION} (max recall)"
else:
    # fallback: max F1 sobre puntos con threshold
    f1_t = 2 * (prec_t * rec_t) / (prec_t + rec_t + 1e-9)
    best_i = int(np.nanargmax(f1_t))
    best_thr = float(thr[best_i])
    method = "fallback max F1"

y_pred_best = (y_prob >= best_thr).astype(int)
coverage_best = float((y_pred_best == 1).mean())
precision_best = float(((y_pred_best == 1) & (y_valid == 1)).sum() / max(1, (y_pred_best == 1).sum()))

print("\n=== THRESHOLD (TRADING) ===")
print("Método:", method)
print("Threshold:", round(best_thr, 4))
print("Coverage (pred=TP):", round(coverage_best, 4))
print("Precision pred=TP :", round(precision_best, 4))

# ================================
# 16) SANITY CHECK ANTI-FUGA
# ================================
y_train_shuf = np.random.permutation(y_train)

model_shuf = xgb.XGBClassifier(**params)
model_shuf.fit(X_train, y_train_shuf, eval_set=[(X_valid, y_valid)], verbose=False)

y_prob_shuf = model_shuf.predict_proba(X_valid)[:, 1]
auc_shuf = roc_auc_score(y_valid, y_prob_shuf) if len(np.unique(y_valid)) > 1 else float("nan")

print("\n=== SANITY CHECK ===")
print("AUC con y barajada (debería ~0.5):", round(float(auc_shuf), 4))
if np.isfinite(auc_shuf) and auc_shuf > 0.60:
    print("🚨 ALERTA: AUC alto con y barajada. Probable fuga/leak.")

# ================================
# 17) IMPORTANCIA DE FEATURES
# ================================
booster = model.get_booster()
gain = booster.get_score(importance_type="gain")
feat_importances = sorted(gain.items(), key=lambda x: x[1], reverse=True)

print("\nTop 20 features por gain:")
for name, val in feat_importances[:20]:
    print(f"{name}: {val:.4f}")

# ================================
# 18) GUARDAR FEATURES, MODELO Y THRESHOLD
# ================================
os.makedirs(BASE_DIR, exist_ok=True)

with open(FEATURES_PATH, "w", encoding="utf-8") as f:
    json.dump(features, f, indent=2)

booster.save_model(MODEL_PATH)

with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
    json.dump(
        {
            "threshold": float(best_thr),
            "threshold_method": method,
            "target_precision": float(TARGET_PRECISION),
            "train_rows": int(len(df_train)),
            "valid_rows": int(len(df_valid)),
            "pos_frac_train": float(pos_frac),
            "coverage_best": float(coverage_best),
            "precision_best": float(precision_best),
            "auc_valid": float(auc) if np.isfinite(auc) else None,
            "auc_shuffled_sanity": float(auc_shuf) if np.isfinite(auc_shuf) else None,
            "nan_feature_threshold": float(NAN_FEATURE_THRESHOLD),
        },
        f,
        indent=2
    )

print("\n✅ Listo.")
print("Features guardadas en:", FEATURES_PATH)
print("Modelo guardado en   :", MODEL_PATH)
print("Threshold guardado en:", THRESHOLD_PATH)