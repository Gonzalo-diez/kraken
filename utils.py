import os
import csv
import math
from datetime import datetime
import pandas as pd
from pathlib import Path

def round_qty_to_step(qty, step_size):
    if not step_size or step_size <= 0:
        return qty
    return math.floor(qty / step_size) * step_size

def round_to_tick(price, tick_size, mode="nearest"):
    if not tick_size or tick_size <= 0:
        return price  # fallback seguro

    q = price / tick_size
    if mode == "down":
        return math.floor(q) * tick_size
    elif mode == "up":
        return math.ceil(q) * tick_size
    else:
        return round(q) * tick_size
    
def normalizar_par(par):
    """
    Asegura que el símbolo del par esté en formato correcto para Binance, por ejemplo: BTC/USDT → BTCUSDT.
    """
    if not isinstance(par, str):
        return ""
    par = par.upper().replace(":", "").replace("/", "").replace(" ", "")
    # Quitar duplicados en USDT si existen errores previos
    if par.count("USDT") > 1:
        parts = par.split("USDT")
        return parts[0] + "USDT"
    return par

def desnormalizar_par(par):
    """
    Convierte un symbol tipo 'HFTUSDT' → 'HFT/USDT'.
    """
    if isinstance(par, str) and par.endswith("USDT") and "/" not in par:
        return par.replace("USDT", "/USDT")
    return par

def determinar_apalancamiento(score, tipo="LONG", atr=None):
    """
    Asigna apalancamiento dinámico basado en score, tipo de operación y volatilidad (ATR).
    """

    # Base por score
    if score >= 45:
        leverage = 10
    elif score >= 40:
        leverage = 9
    elif score >= 35:
        leverage = 8
    elif score >= 30:
        leverage = 6
    else:
        leverage = 5

    # Penalización si ATR es muy alto y el score no es excelente
    if atr is not None and atr > 0.025:
        if score < 45:
            leverage = min(leverage, 6)  # Reduce riesgo si no hay mucha confianza
        else:
            leverage = min(leverage, 8)  # Aun con buen score, baja un poco por volatilidad

    # Penalización adicional si es SHORT y ATR es alto
    if tipo == "SHORT" and atr is not None and atr > 0.02:
        leverage = max(leverage - 1, 5)

    return leverage

def calcular_roi_tp_sl(tipo, entrada, tp, sl, apalancamiento):
    if tipo == "LONG":
        roi_tp = ((tp - entrada) / entrada) * 100 * apalancamiento
        roi_sl = ((sl - entrada) / entrada) * 100 * apalancamiento  # negativo
    else:  # SHORT
        roi_tp = ((entrada - tp) / entrada) * 100 * apalancamiento
        roi_sl = ((entrada - sl) / entrada) * 100 * apalancamiento  # negativo
    return roi_tp, roi_sl

def formatear_roi(roi):
    """
    Redondea y agrega símbolo de porcentaje a un ROI.
    Ej: 3.4567 → '3.46%'
    """
    return f"{roi:.2f}%"

def formatear_monto(monto_usdt):
    """
    Redondea un monto de USDT a dos decimales.
    Ej: 7.8888 → '7.89 USDT'
    """
    return f"{monto_usdt:.2f} USDT"

def registrar_operacion(par, tipo, entrada, tp, sl, roi_tp, roi_sl, score, apalancamiento, grupo, resultado="PENDIENTE", estado="PENDIENTE"):
    os.makedirs("Logs", exist_ok=True)
    path = "registro_operaciones.csv"
    encabezado = "fecha,par,tipo,entrada,tp,sl,roi_tp,roi_sl,score,apalancamiento,grupo,estado,resultado\n"

    
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(encabezado)

    # Conversión segura
    fecha = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    try:
        entrada_str = f"{float(entrada):.6f}"
    except:
        entrada_str = "N/A"
    try:
        tp_str = f"{float(tp):.6f}"
    except:
        tp_str = "N/A"
    try:
        sl_str = f"{float(sl):.6f}"
    except:
        sl_str = "N/A"
    try:
        roi_tp_str = f"{float(roi_tp):.2f}%"
    except:
        roi_tp_str = "N/A"
    try:
        roi_sl_str = f"{float(roi_sl):.2f}%"
    except:
        roi_sl_str = "N/A"

    with open(path, "a", encoding="utf-8") as f:
        f.write(
            f"{fecha},{par},{tipo},{entrada_str},{tp_str},{sl_str},"
            f"{roi_tp_str},{roi_sl_str},{score},{apalancamiento},{grupo},{estado},{resultado}\n"
        )
        
def actualizar_resultado_operacion(par, resultado_binario):
    import csv, os
    path = "registro_operaciones.csv"
    if not os.path.exists(path):
        print(f"⚠️ No existe {path}")
        return

    par_norm = normalizar_par(par)

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        # Detectar nombres reales en el CSV
        col_par = "par" if "par" in fieldnames else next((c for c in fieldnames if c.lower()=="par"), None)
        col_estado = "estado" if "estado" in fieldnames else next((c for c in fieldnames if c.lower()=="estado"), None)
        col_resultado = None
        for c in fieldnames:
            if c.lower() in ("resultado", "resultados"):
                col_resultado = c
                break

        if not (col_par and col_estado and col_resultado):
            print(f"⚠️ Encabezados inesperados en {path}. Se requieren columnas PAR, ESTADO y RESULTADO(S).")
            return

        filas = []
        actualizado = False
        for fila in reader:
            if normalizar_par(fila.get(col_par, "")) == par_norm and fila.get(col_resultado, "").strip().upper() == "PENDIENTE":
                fila[col_resultado] = "0" if resultado_binario == 0 else "1"
                fila[col_estado] = "CERRADA"
                actualizado = True
            filas.append(fila)

    if actualizado:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(filas)
        print(f"✅ Resultado actualizado a {resultado_binario} para {par_norm}")
    else:
        print(f"⚠️ No se encontró registro PENDIENTE para {par_norm}")
        
_COLS_ORDEN = [
    "fecha","par","tipo","precio","tp","sl",
    "roi_tp","roi_sl","score","apalancamiento","grupo","estado","resultados"
]

def actualizar_registro_operaciones(par:str, tipo:str, *,
                                    tp=None, sl=None,
                                    precio=None, roi_tp=None, roi_sl=None,
                                    estado=None, resultados=None,
                                    ruta="registro_operaciones.csv")->bool:
    p = Path(ruta)
    if not p.exists():
        print(f"⚠️ No existe {ruta}")
        return False

    df = pd.read_csv(p, dtype=str)

    # normalizar ambos lados para comparar
    par_norm_objetivo = normalizar_par(par).upper()
    df["_par_norm"] = df["par"].astype(str).apply(lambda x: normalizar_par(x)).str.upper()
    tipo_n = tipo.upper()

    mask = (
        df["_par_norm"].eq(par_norm_objetivo) &
        df["tipo"].astype(str).str.upper().eq(tipo_n) &
        df["estado"].astype(str).str.upper().isin(["PENDIENTE","ABIERTA"])
    )
    if not mask.any():
        print(f"⚠️ No hay fila ABIERTA/PENDIENTE para {par} {tipo}")
        return False

    idx = df[mask].tail(1).index[0]

    def _set(col, val, fmt6=False):
        if val is None: return
        if fmt6:
            try:
                df.at[idx, col] = f"{float(val):.6f}"
            except Exception:
                df.at[idx, col] = str(val)
        else:
            df.at[idx, col] = str(val)

    # numéricos a 6 decimales
    _set("precio", precio, fmt6=True)
    _set("tp", tp, fmt6=True)
    _set("sl", sl, fmt6=True)

    # strings simples
    _set("roi_tp", roi_tp)
    _set("roi_sl", roi_sl)
    _set("estado", estado)
    _set("resultados", resultados)

    # limpiar helper y reordenar
    df.drop(columns=["_par_norm"], inplace=True)
    cols = [c for c in _COLS_ORDEN if c in df.columns] + [c for c in df.columns if c not in _COLS_ORDEN]
    df = df[cols]
    df.to_csv(ruta, index=False)
    print(f"✅ registro_operaciones actualizado: {par} {tipo}")
    return True
        
def guardar_posicion_abierta(datos):
    archivo = "posiciones_abiertas.csv"
    existe = os.path.isfile(archivo)

    # Campos completos esperados en cada fila del CSV
    campos = [
        "fecha", "par", "tipo", "precio_entrada", "tp", "sl",
        "roi_tp", "roi_sl", "score", "entrada", "monto_usdt",
        "cantidad", "estado"
    ]
    
    par_original = datos.get("par", "")
    par_normalizado = normalizar_par(par_original)
    if "/" in par_normalizado or "//" in par_normalizado or ":" in par_normalizado:
        print(f"⚠️ Formato inválido detectado en par: {par_original} → {par_normalizado}")


    try:
        with open(archivo, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=campos)
            
            if not existe:
                writer.writeheader()

            # Asegurar que todos los campos estén presentes
            fila = {campo: datos.get(campo, "") for campo in campos}
            if "fecha" not in fila or not fila["fecha"]:
                fila["fecha"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            writer.writerow(fila)
            print(f"💾 Posición guardada en {archivo}: {fila}")

    except Exception as e:
        print(f"❌ Error al guardar posición en {archivo}: {e}")

def aplicar_multiplicador_roi(score, roi, multiplicadores, roi_max=0.05):
    if score >= 90:
        roi_aplicado = roi * multiplicadores.get("score>=90", 1.2)
    elif score >= 85:
        roi_aplicado = roi * multiplicadores.get("score>=85", 1.0)
    elif score >= 80:
        roi_aplicado = roi * multiplicadores.get("score>=80", 0.8)
    elif score >= 75:
        roi_aplicado = roi * multiplicadores.get("score>=75", 0.6)
    else:
        roi_aplicado = roi * multiplicadores.get("score<75", 0.5)

    # 🔒 Límite máximo de ROI resultante
    return min(roi_aplicado, roi_max)

def obtener_saldo_inicial_diario_csv(get_balance_func, ruta_csv="estado_dia.csv"):
    hoy = datetime.now().strftime("%Y-%m-%d")

    # Si el CSV existe, leer el saldo de hoy si está registrado
    if os.path.exists(ruta_csv):
        with open(ruta_csv, "r") as f:
            lector = csv.DictReader(f)
            for fila in lector:
                if fila["fecha"] == hoy:
                    return float(fila["saldo_inicial"])

    # Si no existe o no hay entrada para hoy, guardar el saldo actual
    saldo_actual = get_balance_func()

    escribir_header = not os.path.exists(ruta_csv)
    with open(ruta_csv, "a", newline="") as f:
        escritor = csv.writer(f)
        if escribir_header:
            escritor.writerow(["fecha", "saldo_inicial"])
        escritor.writerow([hoy, saldo_actual])

    return saldo_actual
