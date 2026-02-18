# Logs Module
import os
import csv
import pandas as pd
import numpy as np
from datetime import datetime
from config import PARAMETROS_DINAMICOS_ACTUALES

LOG_DIR = os.path.join(os.getcwd(), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_SIGNALS_PATH = os.path.join(LOG_DIR, "logs_signals.csv")
SIM_SIGNALS_PATH = os.path.join(LOG_DIR, "sim_signals.csv")

def mostrar_resumen_senales_ejecutadas(senales):
    print("\n--- Resumen de señales ejecutadas en este ciclo ---")
    if not senales:
        print("No se ejecutaron señales en este ciclo.")
    else:
        for señal in senales:
            print(f"✅ {señal['par']} | {señal['tipo']} | ROI: {señal['roi_tp']}%")

def calcular_y_mostrar_roi_proyectado(top_señales):
    if not top_señales:
        print("🎯 ROI total proyectado del ciclo: 0.00% → límite dinámico: 4 posiciones")
        return

    roi_total = sum(s['roi_tp'] for s in top_señales)
    print(f"🎯 ROI total proyectado del ciclo: {roi_total:.2f}% → límite dinámico: 4 posiciones")


def guardar_log_senal_valida(señal):
    archivo = "Logs/logs_señales.csv"
    encabezado = ["timestamp", "par", "tipo", "entrada", "tp", "sl", "roi_tp", "roi_sl", "score", "prioridad", "clasificacion"]

    data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "par": señal.get("par"),
        "tipo": señal.get("tipo"),
        "entrada": señal.get("entrada"),
        "tp": señal.get("tp"),
        "sl": señal.get("sl"),
        "roi_tp": señal.get("roi_tp"),
        "roi_sl": señal.get("roi_sl"),
        "score": señal.get("score"),
        "prioridad": señal.get("prioridad"),
        "clasificacion": señal.get("clasificacion"),
    }

    df = pd.DataFrame([data])

    if not os.path.exists(archivo):
        df.to_csv(archivo, index=False)
    else:
        df.to_csv(archivo, mode='a', index=False, header=False)

        
def _append_row(path: str, data: dict):
    """
    Agrega una fila a un CSV. Si no existe, crea el archivo con header.
    """
    df = pd.DataFrame([data])
    if not os.path.exists(path):
        df.to_csv(path, index=False)
    else:
        df.to_csv(path, index=False, mode="a", header=False)


def guardar_log_descartes(
    par: str,
    roi_tp: float,
    score: float,
    adx: float,
    atr: float,
    motivo: str,
    *,
    tipo: str | None = None,
    grupo: str | None = None,
    ml_prob: float | None = None,
    etapa: str = "analisis",
    extra: dict | None = None,
):
    """
    Loguea una señal descartada (por filtro de volumen, spread, score, ML, etc).

    Esta firma es retrocompatible con las llamadas existentes:
    (par, roi_tp, score, adx, atr, motivo)
    y permite agregar más info vía kwargs.
    """
    now = datetime.utcnow().isoformat()

    data = {
        "timestamp": now,
        "evento": "DESCARTE",
        "etapa": etapa,          # p.ej. 'pre-filtros', 'analisis_tecnico', etc.
        "par": par,
        "tipo": tipo,
        "grupo": grupo,
        "motivo": motivo,
        "roi_tp": roi_tp,
        "score": score,
        "adx": adx,
        "atr": atr,
        "ml_prob": ml_prob,
    }

    if extra and isinstance(extra, dict):
        # Merge sin pisar claves principales
        for k, v in extra.items():
            if k not in data:
                data[k] = v

    _append_row(LOG_SIGNALS_PATH, data)


def guardar_log_ejecucion(
    par: str,
    score: float,
    roi_tp: float,
    adx: float,
    mensaje: str,
    *,
    tipo: str | None = None,
    grupo: str | None = None,
    ml_prob: float | None = None,
    etapa: str = "ejecucion",
    atr: float | None = None,
    roi_sl: float | None = None,
    monto_usdt: float | None = None,
    entrada: float | None = None,
    tp: float | None = None,
    sl: float | None = None,
    spread_ratio: float | None = None,
):
    """
    Loguea una señal considerada válida / ejecutada por el bot.

    Firma retrocompatible con:
    (par, score, roi_tp, adx, mensaje)
    y ampliable con kwargs.
    """
    now = datetime.utcnow().isoformat()

    data = {
        "timestamp": now,
        "evento": "EJECUCION",
        "etapa": etapa,
        "par": par,
        "tipo": tipo,
        "grupo": grupo,
        "mensaje": mensaje,
        "score": score,
        "roi_tp": roi_tp,
        "roi_sl": roi_sl,
        "adx": adx,
        "atr": atr,
        "ml_prob": ml_prob,
        "monto_usdt": monto_usdt,
        "entrada": entrada,
        "tp": tp,
        "sl": sl,
        "spread_ratio": spread_ratio,
    }

    _append_row(LOG_SIGNALS_PATH, data)
    
def loggear_senal(score, roi_tp, roi_sl, par, tipo, grupo):
    """
    Wrapper retrocompatible para el código viejo.
    Lo dejamos apuntar a guardar_log_ejecucion con datos básicos.
    """
    guardar_log_ejecucion(
        par=par,
        score=score,
        roi_tp=roi_tp,
        adx=0.0,
        mensaje="Señal ejecutada (loggear_senal)",
        tipo=tipo,
        grupo=grupo,
        atr=None,
        roi_sl=roi_sl,
        monto_usdt=None,
        entrada=None,
        tp=None,
        sl=None,
        spread_ratio=None,
        etapa="ejecucion",
        ml_prob=None,
    )
    
def guardar_simulacion_senal(
    *,
    par: str,
    symbol_binance: str,
    timeframe: str,
    open_time_ms: int,
    tipo: str,
    grupo: str,
    entry_price: float,
    tp_price: float,
    sl_price: float,
    max_hold_bars: int,
    executed: int,
    score: float | None = None,
    roi_tp: float | None = None,
    roi_sl: float | None = None,
    adx: float | None = None,
    atr: float | None = None,
    ml_prob: float | None = None,
    etapa_descarto: str | None = None,
    motivo_descarto: str | None = None,
    indicadores: dict | None = None,
) -> None:
    """
    Registra una señal simulable en sim_signals.csv.

    - Numéricos faltantes -> np.nan (mejor para Pandas/ML, evita dropna masivo)
    - Textos opcionales faltantes -> np.nan (evita ",," ambiguo)
    - Campos identidad requeridos (par/tipo/etc) -> si faltan, ERROR (fail fast)
    - Si cambia el set de columnas (features), borrá sim_signals.csv antes de regenerar.
    """

    os.makedirs(LOG_DIR, exist_ok=True)

    # Helpers
    def _num(v):
        if v is None:
            return np.nan
        try:
            return float(v)
        except Exception:
            return np.nan

    def _txt_required(v, name: str):
        if v is None:
            raise ValueError(f"Campo requerido None: {name}")
        s = str(v).strip()
        if s == "":
            raise ValueError(f"Campo requerido vacío: {name}")
        return s

    def _txt_optional(v):
        if v is None:
            return np.nan
        s = str(v).strip()
        return np.nan if s == "" else s

    # ID determinista sencillo: par + tipo + timestamp
    signal_id = f"{par}_{tipo}_{int(open_time_ms)}"

    created_at = datetime.utcnow().isoformat()
    open_time_iso = datetime.utcfromtimestamp(open_time_ms / 1000).isoformat()

    executed_flag = 1 if executed else 0

    # DECISIÓN 2: Si NO ejecutada, debe tener etapa y motivo
    if executed_flag == 0:
        if etapa_descarto is None or str(etapa_descarto).strip() == "":
            raise ValueError("Simulación NO ejecutada sin etapa_descarto")
        if motivo_descarto is None or str(motivo_descarto).strip() == "":
            raise ValueError("Simulación NO ejecutada sin motivo_descarto")

    # DECISIÓN 3: Si ejecutada y no hay etapa, marcar explícitamente
    if executed_flag == 1 and (etapa_descarto is None or str(etapa_descarto).strip() == ""):
        etapa_descarto = "ejecutada"

    # Row base
    row = {
        "signal_id": signal_id,
        "created_at": created_at,
        "par": _txt_required(par, "par"),
        "symbol_binance": _txt_required(symbol_binance, "symbol_binance"),
        "timeframe": _txt_required(timeframe, "timeframe"),
        "open_time_ms": int(open_time_ms),
        "open_time_iso": open_time_iso,
        "tipo": _txt_required(tipo, "tipo"),
        "grupo": _txt_required(grupo, "grupo"),

        "entry_price": _num(entry_price),
        "tp_price": _num(tp_price),
        "sl_price": _num(sl_price),
        "max_hold_bars": int(max_hold_bars),

        "executed": int(executed_flag),

        "score": _num(score),
        "roi_tp": _num(roi_tp),
        "roi_sl": _num(roi_sl),
        "adx": _num(adx),
        "atr": _num(atr),
        "ml_prob": _num(ml_prob),

        "etapa_descarto": _txt_optional(etapa_descarto),
        "motivo_descarto": _txt_optional(motivo_descarto),
    }

    # Orden de columnas estable (core)
    fieldnames = [
        "signal_id",
        "created_at",
        "par",
        "symbol_binance",
        "timeframe",
        "open_time_ms",
        "open_time_iso",
        "tipo",
        "grupo",
        "entry_price",
        "tp_price",
        "sl_price",
        "max_hold_bars",
        "executed",
        "score",
        "roi_tp",
        "roi_sl",
        "adx",
        "atr",
        "ml_prob",
        "etapa_descarto",
        "motivo_descarto",
    ]

    # Indicadores extra: siempre como numéricos (np.nan si faltan)
    indicadores = indicadores or {}
    if isinstance(indicadores, dict):
        for k, v in indicadores.items():
            k = str(k)
            if k not in row:
                row[k] = _num(v)
            else:
                row[k] = _num(row[k])
            if k not in fieldnames:
                fieldnames.append(k)

    # Escribir (si cambiaste columnas, borrá el CSV)
    file_exists = os.path.exists(SIM_SIGNALS_PATH)
    with open(SIM_SIGNALS_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)