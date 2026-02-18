# gestion_posiciones.py

import csv
import time
import pandas as pd
from datetime import datetime
from estrategia import analizar_par_wrapper, reanalizar_par_abierto, cargar_datos_y_indicadores
from config import PARAMETROS, contador_sl_consecutivos, drawdown_acumulado
from binance_client import _match_side, obtener_saldo_binance, binance_auth, exchange, limpiar_ordenes_sl, limpiar_ordenes_tp
from utils import obtener_saldo_inicial_diario_csv, normalizar_par, desnormalizar_par, actualizar_registro_operaciones
from data_manager import obtener_ordenes_de_par, obtener_precio_actual, actualizar_posiciones
from validaciones import evaluar_posicion_abierta

saldo_inicial_dia = obtener_saldo_inicial_diario_csv(obtener_saldo_binance)
saldo_actual_usdt = obtener_saldo_binance()
saldo_falso_usdt = 200

def limpiar_csv_posiciones_invalidas():
    """
    Elimina o corrige pares inválidos del CSV de posiciones abiertas.
    """
    try:
        df = pd.read_csv("posiciones_abiertas.csv")
        df["par"] = df["par"].str.replace(":USDT", "", regex=False)
        df_validos = df[df['par'].str.contains("USDT") & (df['par'].str.contains("/"))]
        eliminadas = len(df) - len(df_validos)
        df_validos.to_csv("posiciones_abiertas.csv", index=False)
        print(f"🧽 CSV limpiado. Pares corregidos: {eliminadas}")
    except Exception as e:
        print(f"⚠️ Error limpiando CSV de posiciones inválidas: {e}")

def sincronizar_posiciones_con_binance(ruta_csv="posiciones_abiertas.csv"):
    try:
        posiciones_binance = actualizar_posiciones(binance_auth, force_refresh=True)
        abiertas_binance = [
            p for p in posiciones_binance if float(p.get('contracts', 0)) > 0
        ]
        symbols_binance = {desnormalizar_par(p['symbol']) for p in abiertas_binance}

        try:
            df_csv = pd.read_csv(ruta_csv)
        except FileNotFoundError:
            df_csv = pd.DataFrame(columns=[
                "fecha", "par", "tipo", "precio_entrada", "precio_actual", "tp", "sl",
                "roi_tp", "roi_sl", "score", "entrada", "monto_usdt", "cantidad", "estado"
            ])

        # Filtrar operaciones aún abiertas en CSV que están en Binance
        df_actualizadas = df_csv[df_csv['par'].isin(symbols_binance)]

        # Detectar nuevas posiciones desde Binance que no están en el CSV
        nuevos_registros = []
        for pos in abiertas_binance:
            par = desnormalizar_par(pos['symbol'])
            if par in df_actualizadas['par'].values:
                continue  # Ya está en el CSV
            
            contadores_descartes_tmp = {
                "volumen_24h": 0,
                "spread": 0,
                "volumen_actual": 0,
                "roi_bajo": 0,
                "score_bajo": 0,
                "multiframe": 0,
                "monto_minimo": 0,
                "precio": 0,
                "sin_señales_validas": 0,
                "DF_None": 0,
                "NaN_en_datos": 0,
                "insuficientes_velas": 0,
                "datos_invalidos": 0,
                "volumen_bajo": 0,
                "DF_None": 0,
                "insuficientes_velas": 0,
                "datos_invalidos": 0,
                "resistencia_cerca": 0,
                "soporte_cerca": 0,
                "mercado_lateral_score_bajo": 0,
                "señal_tardia": 0,
                "multiframe_invalido": 0,
                "sobreextension": 0,
                "estructura_alcista": 0,
                "rebote_volumen_fuerte": 0,
                "1h_estructura_alcista": 0,
                "4h_estructura_alcista": 0,
                "rompimiento_resistencia": 0,
                "envolvente_alcista": 0,
                "riesgo_beneficio": 0,
                "estancamiento": 0,
                "precio_invalido": 0,
                "ml_prob_baja": 0,
            }

            señales = analizar_par_wrapper((par, 1500000, PARAMETROS["score_minimo"], saldo_falso_usdt), contadores_descartes_tmp)
            if not señales:
                continue
            señal = señales[0]

            nuevos_registros.append({
                "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "par": par,
                "tipo": señal["tipo"],
                "precio_entrada": float(pos['entryPrice']),
                "precio_actual": float(pos.get("markPrice", 0)),
                "tp": señal["tp"],
                "sl": señal["sl"],
                "roi_tp": señal["roi_tp"],
                "roi_sl": señal["roi_sl"],
                "score": señal["score"],
                "entrada": señal["entrada"],
                "monto_usdt": float(pos.get("notional", 0)),
                "cantidad": float(pos.get("contracts", 0)),
                "estado": "ABIERTA"
            })

        # Asegurar que df_nuevos tenga columnas esperadas
        columnas_esperadas = df_actualizadas.columns if not df_actualizadas.empty else [
            "fecha", "par", "tipo", "precio_entrada", "precio_actual", "tp", "sl",
            "roi_tp", "roi_sl", "score", "entrada", "monto_usdt", "cantidad", "estado"
        ]

        df_nuevos = pd.DataFrame(nuevos_registros, columns=columnas_esperadas)

        # Validación final antes del concat
        if df_nuevos.empty or df_nuevos.dropna(how="all", axis=1).empty:
            df_final = df_actualizadas.copy()
        else:
            df_final = pd.concat([df_actualizadas, df_nuevos], ignore_index=True)

        df_final.to_csv(ruta_csv, index=False)
        print(f"🔄 CSV sincronizado. Posiciones activas: {len(df_final)}")
    except Exception as e:
        print(f"❌ Error al sincronizar CSV con Binance: {e}")

def verificar_estado_operaciones():
    global contador_sl_consecutivos, drawdown_acumulado, saldo_inicial_dia

    try:
        with open("posiciones_abiertas.csv", "r") as f:
            reader = csv.DictReader(f)
            operaciones = list(reader)
    except FileNotFoundError:
        print("⚠️ No se encontró 'posiciones_abiertas.csv'")
        return

    nuevas_operaciones = []
    for op in operaciones:
        if op['estado'] != 'ABIERTA':
            nuevas_operaciones.append(op)
            continue

        par = op['par']
        tipo = op['tipo']
        precio_entrada = float(op['precio_entrada'])
        try:
            tp = float(op['tp']) if op['tp'] not in [None, '', 'nan'] else None
            sl = float(op['sl']) if op['sl'] not in [None, '', 'nan'] else None
        except:
            print(f"⚠️ TP o SL inválido para {op['par']}, se omite.")
            nuevas_operaciones.append(op)
            continue

        if tp is None or sl is None:
            nuevas_operaciones.append(op)
            continue

        monto_usdt = float(op['monto_usdt'])

        try:
            symbol = normalizar_par(par)
            precio_actual = obtener_precio_actual(exchange, symbol)
        except:
            continue

        resultado = None

        if tipo == 'LONG':
            if precio_actual >= tp:
                resultado = 'TP'
            elif precio_actual <= sl:
                resultado = 'SL'
        else:
            if precio_actual <= tp:
                resultado = 'TP'
            elif precio_actual >= sl:
                resultado = 'SL'

        if not resultado:
            try:
                historial = binance_auth.fetch_my_trades(symbol)
                if historial:
                    ultima = max(historial, key=lambda x: x['timestamp'])
                    precio_cierre_real = float(ultima['price'])
                    if abs(precio_cierre_real - tp) / tp < 0.003:
                        resultado = 'TP'
                        precio_actual = precio_cierre_real
                    elif abs(precio_cierre_real - sl) / sl < 0.003:
                        resultado = 'SL'
                        precio_actual = precio_cierre_real
                    else:
                        resultado = 'CERRADA'
                        precio_actual = precio_cierre_real
                    print(f"📉 {par} cerrado por {resultado} | Precio real: {precio_actual:.6f}")
            except Exception as e:
                print(f"⚠️ Error consultando historial de trades para {par}: {e}")
                continue

        if not resultado or resultado == 'CERRADA':
            nuevas_operaciones.append(op)
            continue

        print(f"📉 {par} cerrado por {resultado} | Entrada: {precio_entrada:.6f}, Actual: {precio_actual:.6f}")
        op['estado'] = resultado

        nuevas_operaciones.append(op)
        
        pnl = (precio_actual - precio_entrada) * (monto_usdt / precio_entrada) if tipo == 'LONG' else (precio_entrada - precio_actual) * (monto_usdt / precio_entrada)
        print(f"💰 Resultado {resultado} en {par} | P&L: {pnl:.2f} USDT")

        with open("logs_resultados.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                par, resultado, tipo,
                round(precio_entrada, 6),
                round(precio_actual, 6),
                round(monto_usdt, 2),
                round(pnl, 4)
            ])

        if resultado == 'SL':
            contador_sl_consecutivos += 1
        else:
            contador_sl_consecutivos = 0

        drawdown_actual = max(0, (saldo_inicial_dia - saldo_falso_usdt) / saldo_inicial_dia * 100)
        drawdown_acumulado = max(drawdown_acumulado, drawdown_actual)

        if contador_sl_consecutivos >= PARAMETROS["max_sl_consecutivos"]:
            print("🛑 12 Stop Loss consecutivos. Pausando 3h...")
            time.sleep(10800)
        elif drawdown_acumulado > PARAMETROS["max_drawdown_diario"]:
            print(f"🛑 Drawdown > 20% ({drawdown_acumulado:.2f}%). Pausando 6h...")
            time.sleep(21600)
            
    # Detectar pares activos en Binance
    try:
        posiciones_binance = actualizar_posiciones(binance_auth, force_refresh=True)
        pares_activos_binance = {
            desnormalizar_par(p['symbol']) for p in posiciones_binance if float(p.get('contracts', 0)) > 0
        }
    except Exception as e:
        print(f"⚠️ Error obteniendo posiciones de Binance: {e}")
        pares_activos_binance = set()

    # Filtrar sólo las que siguen abiertas realmente (las demás fueron cerradas)
    nuevas_operaciones = [
        op for op in nuevas_operaciones if op['par'] in pares_activos_binance
    ]

    with open("posiciones_abiertas.csv", "w", newline='') as f:
        fieldnames = ['fecha', 'par', 'tipo', 'precio_entrada', 'precio_actual', 'tp', 'sl', 'roi_tp', 'roi_sl', 'score', 'entrada', 'monto_usdt', 'cantidad', 'estado']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for op in nuevas_operaciones:
            if 'cantidad' not in op:
                op['cantidad'] = ""
            writer.writerow(op)
            
def esperar_sin_ordenes(symbol, tipo, prefix="TP_", tipos=("TAKE_PROFIT","TAKE_PROFIT_MARKET","LIMIT"), max_intentos=8):
    ps_need = "LONG" if tipo.upper()=="LONG" else "SHORT"
    for _ in range(max_intentos):
        ordenes = obtener_ordenes_de_par(binance_auth, symbol, force_refresh=True)
        rem = []
        for o in ordenes:
            cid = (o.get("clientOrderId") or o.get("info",{}).get("clientOrderId",""))
            t   = (o.get("type") or o.get("info",{}).get("type","")).upper()
            ps  = (o.get("positionSide") or o.get("info",{}).get("positionSide","")).upper()
            es_del_tipo = (cid.startswith(prefix)) or (t in tipos)
            if es_del_tipo and _match_side(ps, ps_need):   # ← acepta BOTH
                rem.append(o)
        if not rem: break
        time.sleep(0.35)
            
def _es_stop(o):
    t = (o.get('type') or o['info'].get('type') or '').upper()
    return t in ('STOP', 'STOP_MARKET', 'TRIGGER')

def _es_take(o):
    t = (o.get('type') or o['info'].get('type') or '').upper()
    return t in ('TAKE_PROFIT', 'TAKE_PROFIT_MARKET', 'LIMIT', 'LIMIT_MAKER')

def _precio_stop(o):
    # usa stopPrice si existe, si no price
    sp = o.get('stopPrice') or o['info'].get('stopPrice') or o.get('price') or o['info'].get('price')
    return float(sp) if sp is not None else None

def obtener_tp_sl_actuales(symbol: str, tipo: str):
    side_need = 'sell' if tipo.upper() == 'LONG' else 'buy'
    ps_need = 'LONG' if tipo.upper() == 'LONG' else 'SHORT'
    orders = binance_auth.fetch_open_orders(symbol)  # si quieres, force refresh donde la uses
    orders = [o for o in orders
              if (o.get('side','') or o['info'].get('side','')).lower() == side_need
              and (o.get('reduceOnly') or o['info'].get('reduceOnly') in (True, 'true')
                   or o['info'].get('closePosition') in (True, 'true'))
              and _match_side((o.get('positionSide') or o['info'].get('positionSide','')).upper(), ps_need)]
    sl_o = next((o for o in orders if _es_stop(o)), None)
    tp_o = next((o for o in orders if _es_take(o)), None)
    sl_actual = _precio_stop(sl_o) if sl_o else None
    tp_actual = _precio_stop(tp_o) if tp_o else None
    return sl_actual, tp_actual
        
def ajustar_tp_dinamico(binance_auth, symbol, tipo, sl, entrada, margen_pct=0.005):
    porcentaje_tp = 0.05  # 6% de ganancia
    nuevo_tp = entrada * (1 + porcentaje_tp) if tipo.upper() == "LONG" else entrada * (1 - porcentaje_tp)

    precio_actual = obtener_precio_actual(exchange, symbol)

    # ❌ Validar que el TP no esté mal orientado respecto al precio de entrada
    if (tipo.upper() == "LONG" and nuevo_tp <= entrada) or \
       (tipo.upper() == "SHORT" and nuevo_tp >= entrada):
        print(f"⛔ TP en {symbol} inválido: no supera la entrada en dirección de ganancia.")
        return

    # ❌ Evitar activación inmediata
    if (tipo.upper() == "SHORT" and precio_actual <= nuevo_tp) or \
       (tipo.upper() == "LONG" and precio_actual >= nuevo_tp):
        print(f"⚠️ TP en {symbol} ya fue alcanzado. No se puede crear TAKE_PROFIT_MARKET.")
        return

    distancia = abs(entrada - nuevo_tp) / entrada
    if distancia < margen_pct:
        print(f"⚠️ TP por porcentaje muy cercano para {symbol}. No se actualiza.")
        return
    
    riesgo = abs(entrada - sl)
    beneficio = abs(nuevo_tp - entrada)
    if riesgo == 0 or beneficio / riesgo < 0.99:
        print(f"⛔ No se puede ajustar TP en {symbol}: relación riesgo/beneficio inválida → {beneficio:.6f} / {riesgo:.6f} = {beneficio / riesgo:.2f}")
        return

    binance_auth.create_order(
        symbol=symbol,
        side="SELL" if tipo.upper() == "LONG" else "BUY",
        type="TAKE_PROFIT_MARKET",
        amount=None,  # con closePosition=True no envíes amount
        params={
            "stopPrice": round(nuevo_tp, 6),
            "closePosition": True,
            "positionSide": "LONG" if tipo.upper() == "LONG" else "SHORT",  # <-- agregado
            "clientOrderId": f"TP_{symbol}_{datetime.now().strftime('%H%M%S%f')}",
        }
    )
    print(f"✅ TP por porcentaje ajustado para {symbol}: {nuevo_tp:.6f}")
    return float(round(nuevo_tp, 6))

def ajustar_sl_dinamico(binance_auth, symbol, tipo, sl_actual, entrada, margen_pct=0.005):
    porcentaje_sl = 0.02
    propuesto = entrada * (1 - porcentaje_sl) if tipo.upper() == "LONG" else entrada * (1 + porcentaje_sl)
    precio_actual = obtener_precio_actual(exchange, symbol)

    if tipo.upper() == "LONG":
        if propuesto <= sl_actual or propuesto >= precio_actual * (1 - margen_pct): return
    else:
        if propuesto >= sl_actual or propuesto <= precio_actual * (1 + margen_pct): return

    binance_auth.create_order(
        symbol=symbol,
        side="SELL" if tipo.upper() == "LONG" else "BUY",
        type="STOP_MARKET",
        amount=None,
        params={
            "stopPrice": round(propuesto, 6),
            "closePosition": True,
            "positionSide": "LONG" if tipo.upper() == "LONG" else "SHORT",
            "clientOrderId": f"SL_{symbol}_{datetime.now().strftime('%H%M%S%f')}",
        }
    )
    print(f"✅ SL por porcentaje ajustado para {symbol}: {propuesto:.6f}")
    return float(round(propuesto, 6))

def puede_ajustar_sl_dinamico(tipo, sl_actual, precio_actual, entrada, porcentaje_sl=0.02, margen_pct=0.005):
    propuesto = entrada * (1 - porcentaje_sl) if tipo.upper() == "LONG" else entrada * (1 + porcentaje_sl)

    if tipo.upper() == "LONG":
        # mejora = subir SL hacia el precio; no superar el precio_actual - margen
        if propuesto <= sl_actual: return False
        if propuesto >= precio_actual * (1 - margen_pct): return False
    else:
        # mejora = bajar SL hacia el precio; no superar el precio_actual + margen
        if propuesto >= sl_actual: return False
        if propuesto <= precio_actual * (1 + margen_pct): return False

    # distancia mínima
    if abs(propuesto - sl_actual) / max(1e-9, sl_actual) < margen_pct: return False
    return True

def puede_ajustar_tp_dinamico(tipo, entrada, precio_actual, porcentaje_tp=0.05, margen_pct=0.005):
    nuevo_tp = entrada * (1 + porcentaje_tp) if tipo.upper() == "LONG" else entrada * (1 - porcentaje_tp)

    # ❌ No va en dirección de ganancia
    if (tipo.upper() == "LONG" and nuevo_tp <= entrada) or \
       (tipo.upper() == "SHORT" and nuevo_tp >= entrada):
        return False

    # ❌ Ya fue alcanzado
    if (tipo.upper() == "LONG" and precio_actual >= nuevo_tp) or \
       (tipo.upper() == "SHORT" and precio_actual <= nuevo_tp):
        return False

    # ❌ Demasiado cercano
    if abs(entrada - nuevo_tp) / entrada < margen_pct:
        return False

    return True

def gestionar_ordenes_tp_sl_dinamico(
    binance_auth, symbol, tipo, entrada, cantidad, atr, precio_actual,
    roi_actual, roi_inicial, score_actual, score_inicial, margen_pct=0.005
):
    try:
        # 1) Gate simple: exige mejora (ROI o score)
        mejora_roi    = roi_actual > roi_inicial
        mejora_score  = score_actual > score_inicial
        empeora_score = score_actual < score_inicial
        if not ((tipo == "LONG" and (mejora_roi or mejora_score)) or
                (tipo == "SHORT" and (mejora_roi or empeora_score))):
            print(f"⚠️ {symbol}: sin mejora técnica/ROI → no actualizo TP/SL")
            return

        # 2) Estado actual de cierres
        sl_actual, tp_actual = obtener_tp_sl_actuales(symbol, tipo)
        if sl_actual is None or tp_actual is None:
            datos = reanalizar_par_abierto(symbol, tipo)
            if datos:
                if sl_actual is None: sl_actual = datos.get("sl", entrada)
                if tp_actual is None: tp_actual = datos.get("tp", entrada)

        # 3) TP fijo
        if puede_ajustar_tp_dinamico(tipo, entrada, precio_actual, porcentaje_tp=0.05, margen_pct=margen_pct):
            limpiar_ordenes_tp(binance_auth, symbol, tipo=tipo)
            # default incluye LIMIT para capturar TPs tipo LIMIT reduceOnly
            esperar_sin_ordenes(symbol, tipo)  
            tp_nuevo = ajustar_tp_dinamico(
                binance_auth, symbol=symbol, tipo=tipo, sl=sl_actual or entrada,
                entrada=entrada, margen_pct=margen_pct
            )
            if tp_nuevo:
                actualizar_registro_operaciones(desnormalizar_par(symbol), tipo, tp=tp_nuevo)
        else:
            print(f"⛔ TP en {symbol}: propuesta inválida o alcanzada. No actualizo.")

        # 4) SL fijo
        if puede_ajustar_sl_dinamico(tipo, sl_actual or entrada, precio_actual, entrada, porcentaje_sl=0.02, margen_pct=margen_pct):
            limpiar_ordenes_sl(binance_auth, symbol, tipo=tipo)
            esperar_sin_ordenes(symbol, tipo, prefix="SL_", tipos=("STOP","STOP_MARKET"))
            sl_nuevo = ajustar_sl_dinamico(
                binance_auth, symbol=symbol, tipo=tipo,
                sl_actual=sl_actual or entrada, entrada=entrada, margen_pct=margen_pct
            )
            if sl_nuevo:
                actualizar_registro_operaciones(desnormalizar_par(symbol), tipo, sl=sl_nuevo)
        else:
            print(f"⛔ SL en {symbol}: nueva protección no mejora la actual.")

    except Exception as e:
        print(f"❌ Error al gestionar TP/SL fijos para {symbol}: {e}")


def gestionar_ordenes_tp_sl_inteligente(binance_auth, margen_pct=0.003):
    """
    Evalúa todas las posiciones abiertas en Binance y gestiona dinámicamente las órdenes TP/SL,
    utilizando trailing o ajuste según mejoras en ROI o score técnico.
    """
    try:
        posiciones = actualizar_posiciones(binance_auth, force_refresh=True)
        abiertas = [p for p in posiciones if float(p.get("contracts", 0)) > 0]

        if not abiertas:
            print("⚠️ No se detectaron posiciones abiertas desde Binance.")
            return

        try:
            df_ini = pd.read_csv("posiciones_iniciales.csv")
            df_ini["symbol"] = df_ini["symbol"].astype(str).str.strip().str.upper()
        except FileNotFoundError:
            print("⚠️ Archivo posiciones_iniciales.csv no encontrado.")
            return

        for pos in abiertas:
            symbol = normalizar_par(pos["symbol"])
            side = pos["side"].lower()
            tipo = "LONG" if side in ["buy", "long"] else "SHORT"
            entrada = float(pos["entryPrice"])
            cantidad = float(pos["contracts"])

            # Buscar ROI y Score inicial
            fila = df_ini[df_ini["symbol"].str.strip().str.upper() == symbol.strip().upper()]
            if fila.empty:
                print(f"⚠️ {symbol} no encontrado en posiciones_iniciales.csv")
                continue

            precio_inicial = float(fila["entrada"].values[0])
            roi_inicial = float(fila["roi_inicial"].values[0])
            score_inicial = int(fila["score_inicial"].values[0])
            
            df = cargar_datos_y_indicadores(symbol)
            
            hora_entrada = pos.get("updateTime", 0)  # timestamp en milisegundos
            if hora_entrada:
                dt_entrada = datetime.fromtimestamp(int(hora_entrada) / 1000)
                minutos_abierto = (datetime.now() - dt_entrada).total_seconds() / 60
            else:
                minutos_abierto = None

            # 🔍 Obtener datos actualizados desde estrategia.py
            datos = reanalizar_par_abierto(symbol, tipo)
            if not datos:
                print(f"⚠️ Error al reanalizar {symbol}")
                continue

            score_actual = datos["score"]
            roi_tp = datos["roi_tp"]
            precio_actual = datos["precio_actual"]
            atr = datos["atr"]
            
            roi_precio = ((precio_actual - precio_inicial) / precio_inicial * 100) if tipo == "LONG" else ((precio_inicial - precio_actual) / precio_inicial * 100)

            # 🔁 ROI actual basado en TP esperado
            roi_actual = roi_precio
            
            # 🚦 Detectar mejora para actualizar valores iniciales
            variacion_pct = abs(precio_actual - precio_inicial) / precio_inicial
            
            decision = evaluar_posicion_abierta(symbol, df, tipo, precio_inicial, precio_actual, minutos_abierto)
            
            # 📈 Lógica inteligente de gestión
            gestionar_ordenes_tp_sl_dinamico(
                binance_auth,
                symbol, tipo, entrada, cantidad, atr, precio_actual,
                roi_actual, roi_inicial, score_actual, score_inicial, margen_pct
            )

            if decision["accion"] in ["mantener", "reforzar"] and decision["score"] >= score_inicial:
                print(f"🔄 {symbol} mejoró precio y ROI → actualizando valores en posiciones_iniciales.csv")
                df_ini.loc[df_ini["symbol"] == symbol, "entrada"] = precio_actual
                df_ini.loc[df_ini["symbol"] == symbol, "precio_actual"] = precio_actual
                df_ini.loc[df_ini["symbol"] == symbol, "roi_inicial"] = roi_actual
                df_ini.loc[df_ini["symbol"] == symbol, "score_inicial"] = score_actual
                df_ini.to_csv("posiciones_iniciales.csv", index=False)


    except Exception as e:
        print(f"❌ Error en gestionar_ordenes_tp_sl_inteligente: {e}")
