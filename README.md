# 🐙 Kraken — Algorithmic Trading System

Kraken es un sistema modular de trading algorítmico desarrollado en Python, diseñado para generar, evaluar y filtrar señales en mercados cripto utilizando análisis técnico, simulación de resultados y modelos de Machine Learning.

El proyecto combina:

- Generación de señales técnicas
- Simulación histórica TP/SL
- Evaluación probabilística con XGBoost
- Gestión dinámica de riesgo
- Arquitectura modular orientada a extensibilidad

---

# 🎯 Objetivo del Proyecto

Construir un sistema de trading automatizado capaz de:

1. Detectar señales técnicas con reglas estructuradas
2. Simular resultados históricos (TP / SL)
3. Entrenar modelos predictivos sobre resultados reales del bot
4. Filtrar señales con probabilidad ajustada
5. Optimizar el balance entre precisión y cobertura

Kraken no busca solo generar señales, sino cuantificar su calidad estadística.

---

# 🏗 Arquitectura General

Kraken está estructurado en módulos independientes:

- `estrategia.py` → generación de señales técnicas
- `indicadores.py` → cálculo de indicadores técnicos
- `validaciones.py` → filtros adicionales de calidad
- `config.py` → parámetros centralizados
- `simulación/` → evaluación histórica TP/SL
- `ml/` → entrenamiento y evaluación de modelos
- `models/` → modelos entrenados y metadata

El diseño permite separar:

- Lógica de mercado
- Lógica de simulación
- Lógica de predicción

---

# 📊 Pipeline del Sistema

## 1️⃣ Generación de Señales

Se aplican reglas técnicas multiframe sobre cada par:

- EMAs
- RSI
- ATR
- Validaciones de volumen
- Score técnico ponderado

Cada señal contiene:
- Entry
- TP
- SL
- Metadata contextual

---

## 2️⃣ Simulación Histórica

Las señales se evalúan contra datos históricos para determinar:

- TP alcanzado
- SL alcanzado
- Barras hasta resultado
- Métricas auxiliares

Esto genera el dataset base para ML.

---

## 3️⃣ Modelos de Machine Learning

Kraken incluye dos modelos principales:

---

## 📌 Model 1 — Market Signals Model

Entrenado sobre dataset agregado multi-asset.

### Características:
- Split temporal 80/20
- Manejo de desbalance
- Optimización por F1
- Evaluación estándar (Accuracy, AUC)

### Rol:
Modelo base para evaluar calidad estadística general de señales.

---

## 📌 Model 2 — Bot Outcome Model

Entrenado directamente sobre resultados simulados del bot.

### Características:
- Control explícito anti-fuga
- Features derivadas sin uso de información futura
- Evaluación por tipo (LONG/SHORT)
- Precision@TopK
- Threshold optimizado para precisión objetivo (trading-driven)
- Sanity check con labels barajadas

### Rol:
Filtro probabilístico operativo para uso real en el bot.

---

# ⚙️ Manejo de Datos y Seguridad

- Variables sensibles gestionadas mediante `.env`
- Dataset y modelos pesados excluidos del repositorio
- Separación entre código fuente y artefactos generados
- Split temporal para evitar data leakage

---

# 📈 Métricas Clave

Kraken no se evalúa solo con accuracy.

Se prioriza:

- Precision en señales ejecutadas
- Coverage (porcentaje de señales aceptadas)
- AUC
- Robustez ante labels barajadas

En trading, alta precisión suele ser preferible a alto recall.

---

# ⚠️ Limitaciones Actuales

- Dependencia de calidad del dataset histórico
- Sensibilidad a cambios estructurales del mercado
- Posible sesgo inducido por reglas base del bot
- Necesidad de validación walk-forward completa

---

# 🚀 Próximos Pasos

- Implementar validación walk-forward expandida
- Cross-validation temporal por ventanas
- Backtesting integrado con capital dinámico
- Feature importance tracking entre versiones
- Evaluación por régimen de mercado

---

# 🧠 Filosofía del Proyecto

Kraken no intenta predecir el mercado desde cero.

Parte de una estrategia técnica estructurada y aplica ML como filtro probabilístico para mejorar la calidad esperada de las entradas.

El enfoque es híbrido:

Reglas determinísticas + Probabilidad estadística.

---

# 📂 Requisitos

- Python 3.10+
- pandas
- numpy
- xgboost
- scikit-learn
- python-dotenv

Instalación:

```bash
pip install -r requirements.txt
```

# 🔮 Future Directions — Kraken Research Roadmap

Kraken se encuentra en evolución constante.  
Las siguientes líneas de investigación representan posibles caminos futuros para mejorar robustez, adaptabilidad y capacidad predictiva del sistema.

El objetivo no es aumentar complejidad por sí misma, sino mejorar estabilidad fuera de muestra y consistencia operativa.

---

# 1️⃣ Deep Learning para Series Temporales

Explorar arquitecturas secuenciales diseñadas para modelar dependencias temporales complejas:

- LSTM / GRU
- Temporal Convolutional Networks (TCN)
- Transformers adaptados a time-series financieras

## Hipótesis

Modelos secuenciales podrían capturar patrones dinámicos no lineales que modelos basados en árboles (como XGBoost) no modelan explícitamente.

## Trade-offs

- Mayor riesgo de overfitting
- Requiere mayor volumen de datos
- Entrenamiento más costoso
- Menor interpretabilidad

Se priorizará validación walk-forward estricta antes de considerar uso operativo.

---

# 2️⃣ Segmentación por Régimen de Mercado (Integración con RegimeFlow)

Integrar clasificación de régimen macro o estructural:

- Mercado tendencial
- Mercado lateral
- Alta volatilidad
- Baja volatilidad

Entrenar modelos especializados por régimen y seleccionar dinámicamente el modelo activo.

## Hipótesis

La ventaja estadística (edge) puede ser condicional al contexto de mercado.

Modelos especializados podrían superar un único modelo global.

---

# 3️⃣ Ensemble de Modelos

Construir arquitectura de votación o ponderación combinando:

- Modelo base XGBoost
- Modelo específico por activo
- Modelo específico por régimen
- Modelo entrenado en distintos horizontes temporales

Objetivo:
Reducir dependencia de un único clasificador y mejorar estabilidad estadística.

---

# 4️⃣ Investigación Cuantitativa Inspirada en Enfoques Sistemáticos

Adoptar principios asociados a estrategias cuantitativas robustas:

- Combinación de múltiples señales simples
- Diversificación estadística
- Reducción de complejidad innecesaria
- Validación estricta fuera de muestra
- Priorización de robustez sobre sofisticación

El enfoque será sistemático y empírico, evitando optimización excesiva.

---

# 5️⃣ Walk-Forward Validation Completa

Implementar:

- Ventanas deslizantes de entrenamiento
- Evaluación por períodos históricos independientes
- Comparación entre versiones de modelo

Objetivo:
Medir degradación temporal y evitar sobreajuste estructural.

---

# 6️⃣ Monitoreo y Aprendizaje Continuo

Evaluar integración de:

- Drift detection
- Reentrenamiento periódico
- Tracking de métricas operativas
- Comparación contra baseline simple

---

# Filosofía Técnica

La evolución futura de Kraken seguirá el principio:

**Robustez estadística > Complejidad del modelo**

La meta no es el modelo más sofisticado, sino el que mantenga rendimiento estable fuera de muestra bajo distintos contextos de mercado.

---

# Nota Final

Toda nueva línea de investigación deberá demostrar:

- Mejora estadísticamente significativa
- Estabilidad temporal
- Coherencia económica
- Ausencia de fuga de información

La complejidad no será adoptada sin evidencia empírica sólida.