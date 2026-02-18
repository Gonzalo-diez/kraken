# Kraken ML Models

Este directorio contiene dos modelos de Machine Learning desarrollados para mejorar la toma de decisiones del bot de trading Kraken.

Ambos modelos utilizan XGBoost como clasificador binario (TP = 1, SL = 0), pero fueron entrenados con datasets y enfoques distintos.

---

# 1️⃣ Market Signals Model

## Objetivo

Predecir la probabilidad de éxito (Take Profit vs Stop Loss) utilizando un dataset agregado de señales técnicas provenientes de múltiples activos.

## Dataset

- Archivo: `signals_dataset.parquet`
- Datos multi-asset
- Label binaria `y` (1 = TP, 0 = SL)
- Ordenamiento temporal previo al split

## Metodología

- Split temporal 80% train / 20% validation
- Manejo de desbalance mediante `scale_pos_weight`
- Evaluación con:
  - Accuracy
  - F1-score
  - ROC-AUC
- Optimización de threshold basada en F1

## Fortalezas

- Dataset amplio y diversificado
- Split temporal correcto (sin shuffle)
- Ajuste de clases desbalanceadas
- Threshold optimizado en validación

## Debilidades

- Posible riesgo de fuga si el dataset original no fue estrictamente depurado
- Optimización basada en F1, que no necesariamente es la métrica ideal para trading real
- No segmenta evaluación por tipo (LONG / SHORT)
- Sensible a calidad del merge previo entre señales y outcomes

---

# 2️⃣ Bot Outcome Model

## Objetivo

Predecir la probabilidad de TP utilizando resultados reales obtenidos de la simulación del bot.

Este modelo funciona como filtro probabilístico sobre señales generadas por la estrategia base.

## Dataset

- Archivo: `sim_signals_with_outcomes.parquet`
- Label construida desde `outcome_sim`
  - TP → 1
  - SL → 0
- Split temporal basado en cuantiles de fecha

## Feature Engineering

- Eliminación explícita de variables con fuga de información:
  - `exit_price_sim`
  - `bars_to_outcome`
  - `mfe_pct`
  - `mae_pct`
  - variables del bot como `executed`
- Conversión de precios absolutos a distancias porcentuales
- Flags contextuales:
  - `is_long`
  - `is_core`
- Eliminación de features con NaNs masivos

## Metodología

- Split temporal 80% train / 20% validation
- Ajuste por desbalance (`scale_pos_weight`)
- Evaluación avanzada:
  - AUC global
  - Evaluación por tipo (LONG / SHORT)
  - Precision@Top 10% y Top 5%
- Optimización de threshold orientada a precisión objetivo (trading-driven)
- Sanity check anti-fuga con labels barajadas

## Fortalezas

- Control explícito contra fuga de información
- Evaluación orientada a uso real en trading
- Threshold optimizado para alta precisión
- Análisis segmentado por tipo de señal
- Sanity check estadístico

## Debilidades

- Puede aprender sesgos de la estrategia base (policy bias)
- Dependiente de calidad y realismo de la simulación
- Sensible a cambios estructurales en reglas del bot

---

# Comparación General

| Aspecto | Market Model | Bot Outcome Model |
|----------|--------------|------------------|
| Dataset | Señales agregadas | Resultados simulados del bot |
| Anti-leak explícito | Parcial | Fuerte |
| Optimización threshold | F1 | Precisión objetivo |
| Evaluación por tipo | No | Sí |
| Orientación trading real | Media | Alta |

---

# Conclusión

El **Market Signals Model** sirve como baseline general basado en señales técnicas agregadas.

El **Bot Outcome Model** está más alineado con uso operativo real, al estar entrenado directamente sobre resultados del bot y optimizado para precisión en contexto de trading.

La elección final depende del objetivo:
- Exploración general de señales → Market Model
- Filtro probabilístico operativo → Bot Outcome Model