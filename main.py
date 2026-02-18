# Archivo principal para ejecutar el bot
import json
import os
import time
import threading
import math
from functools import partial
import pandas as pd
from binance_client import inicializar_mercados, obtener_saldo_binance, binance_auth, exchange, ejecutar_orden_market, limpiar_ordenes_residuales
from data_lake import update_from_exchange, update_from_exchange_with_features, update_raw_from_exchange
from indicadores import calcular_rr_dinamico, calcular_tp_por_riesgo_ajustado, obtener_tick_size
from validaciones import evaluar_posicion_abierta
from estrategia import ajustar_estrategia_mercado, analizar_par_wrapper, cargar_datos_y_indicadores
from telegram import enviar_mensaje_telegram, enviar_resumen_posiciones_abiertas
from gestion_posiciones import verificar_estado_operaciones, sincronizar_posiciones_con_binance
from logs import mostrar_resumen_senales_ejecutadas, calcular_y_mostrar_roi_proyectado, loggear_senal
from config import MODO_EJECUCION, PARAMETROS, PARES, PARAMETROS_GRUPO
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from utils import desnormalizar_par, guardar_posicion_abierta, normalizar_par, obtener_saldo_inicial_diario_csv, round_to_tick
from data_manager import actualizar_posiciones, obtener_ordenes_abiertas, ohlcv_cache

_rate_sem = threading.Semaphore(2)

exchange.load_markets()

def contar_posiciones_abiertas_binance():
    try:
        posiciones = actualizar_posiciones(binance_auth, force_refresh=True)
        abiertas = [p for p in posiciones if float(p.get('contracts', 0)) > 0]
        return len(abiertas)
    except Exception as e:
        print(f"⚠️ Error al contar posiciones desde Binance: {e}")
        return 0

futures_markets = inicializar_mercados()
if not futures_markets:
    print("⚠️ No se pudieron cargar mercados de futuros. Revisa API keys, conexión o hora del sistema.")
    raise SystemExit(1)

markets = futures_markets
symbols_futuros = set(markets.keys())

pares_core = [par for par in PARES["core"] if f"{par}:USDT" in symbols_futuros]
pares_satelite = [par for par in PARES["satelite"] if f"{par}:USDT" in symbols_futuros]

print(f"📊 Total pares válidos: CORE={len(pares_core)} | SATÉLITE={len(pares_satelite)}")


top_señales = []

contadores_descartes = {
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
    "duplicados_exactos": 0,
    "pares_con_tp_sl": 0,
    "pares_abiertos": 0,
    "senial_incompleta": 0,
    "tipo_orden_invalido": 0,
    "ml_prob_baja": 0,
}

def _safe_update(par):
    with _rate_sem:
        update_raw_from_exchange(exchange, par, "15m", limit=500, store="week")
        update_raw_from_exchange(exchange, par, "4h",  limit=200, store="month")

        r15 = update_from_exchange_with_features(exchange, par, "15m", limit=500, store="week")
        r4h = update_from_exchange_with_features(exchange, par, "4h",  limit=200, store="month")

    return par, r15, r4h

def run_bot():
    global saldo_falso_usdt
    global saldo_actual_usdt
    print("🔹 Bot de trading Kraken iniciado...")
    
    #limpiar_csv_posiciones_invalidas()

    try:
        saldo_falso_usdt = 1000000
        saldo_actual_usdt = obtener_saldo_binance()
        saldo_inicial_dia = obtener_saldo_inicial_diario_csv(obtener_saldo_binance)
        print(f"💼 Saldo disponible en Binance Futures: {saldo_actual_usdt:.2f} USDT")
    except Exception as e:
        print(f"⚠️ Error al obtener el saldo: {e}")
        enviar_mensaje_telegram(f"⚠️ Error al obtener saldo: {str(e)}")
        saldo_actual_usdt = 0

    try:
        if datetime.now().hour == 0 and datetime.now().minute < 10:
            PARAMETROS["saldo_inicial_dia"] = obtener_saldo_inicial_diario_csv(obtener_saldo_binance)
            print(f"📅 Nuevo día detectado. Saldo inicial actualizado: {PARAMETROS['saldo_inicial_dia']:.2f} USDT")
        
        while True:   
            ohlcv_cache.clear()
            if MODO_EJECUCION != "sim":
                limpiar_ordenes_residuales()
                        
            todos = pares_core + pares_satelite
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(_safe_update, par) for par in todos]
                for f in as_completed(futs):
                    par, r15, r4h = f.result()
                    if r4h["candles_added"] > 0:
                        print(f"📥 {par} [4h/month] → {r4h['candles_added']} nuevas | features_upserted={r4h['features_upserted']}")
                    if r15["candles_added"] > 0 or r15["features_upserted"] > 0:
                        print(f"🗓️ {par} [15m/week] → {r15}")
                
            posiciones_actuales = actualizar_posiciones(binance_auth, force_refresh=True)
            ordenes_abiertas_actuales = obtener_ordenes_abiertas(binance_auth, force_refresh=True)
            descartadas_por_roi_score = 0
            senales_validas = []
            senales_ejecutadas = []
            
            drawdown_actual = max(0, (saldo_inicial_dia - saldo_falso_usdt) / saldo_inicial_dia * 100)
            if drawdown_actual >= PARAMETROS["max_drawdown_diario"]:
                print(f"🛑 Drawdown diario alcanzado ({drawdown_actual:.2f}%). Pausando bot por 6 horas...")
                enviar_mensaje_telegram(f"🛑 Drawdown diario del {drawdown_actual:.2f}%. Bot pausado por seguridad.")
                time.sleep(21600)  # Pausa de 6 horas

            
            # 🔍 Verificar órdenes abiertas sin posición activa
            if MODO_EJECUCION != "sim":
                verificar_estado_operaciones()

            # 🔧 Ajustar estrategia de mercado según condiciones (ADX/ATR)
            try:
                ajustar_estrategia_mercado()
            except Exception as e:
                print(f"⚠️ Error al ajustar estrategia: {e}")
           

            # 🧩 Validar y sincronizar CSV
            if MODO_EJECUCION != "sim":
                try:
                    mensaje = sincronizar_posiciones_con_binance()
                    print(mensaje)
                except Exception as e:
                    print(f"⚠️ Error al sincronizar posiciones con Binance: {e}")

            print("--- Ciclo de análisis iniciado ---")
           
            print(f"⏰ Iniciando ciclo de trading: {datetime.now().strftime('%H:%M:%S')}")
            
            # 🔁 Preparar todos los pares (CORE + SATÉLITE) con sus parámetros
            args_all = []
            for par in pares_core:
                p = PARAMETROS_GRUPO["core"]
                args_all.append((par, p["volumen_min_24h"], p["score_min"], saldo_falso_usdt, "core"))

            for par in pares_satelite:
                p = PARAMETROS_GRUPO["satelite"]
                args_all.append((par, p["volumen_min_24h"], p["score_min"], saldo_falso_usdt, "satelite"))


            # 🧠 Ajustar cantidad de hilos en función de núcleos del sistema
            num_hilos = max(1, min(len(args_all), 8))
            if len(args_all) == 0:
                print("⚠️ No hay pares válidos para analizar. Saltando ciclo.")
                time.sleep(60)
                continue
            print(f"🚀 Analizando {len(args_all)} pares con {num_hilos} hilos...")

            candidatas = []

            with ThreadPoolExecutor(max_workers=num_hilos) as executor:
                wrapper_con_contador = partial(analizar_par_wrapper, contadores_descartes=contadores_descartes)
                resultados = list(executor.map(wrapper_con_contador, args_all))
                for lista in resultados:
                    if isinstance(lista, list):
                        candidatas.extend(lista)

            # 🔍 Separar señales override y normales
            candidatas_extra = [señal for señal in candidatas if señal.get("override", False)]
            candidatas_normales = [señal for señal in candidatas if not señal.get("override", False)]
            
            candidatas_originales = candidatas.copy()

            # 🔄 Unir todas y priorizar por score y ROI
            todas_las_senales = candidatas_normales + candidatas_extra
            
            # ✅ Eliminar duplicados exactos por 'par', 'tipo' y 'entrada'
            n_total = len(todas_las_senales)
            vistas = set()
            senales_unicas = []
            for s in todas_las_senales:
                clave = (normalizar_par(s['par']).upper(), s['tipo'], round(s['entrada'], 6))
                if clave not in vistas:
                    vistas.add(clave)
                    senales_unicas.append(s)

            contadores_descartes["duplicados_exactos"] += (n_total - len(senales_unicas))
            todas_las_senales = sorted(senales_unicas, key=lambda x: (x['score'], x['roi_tp']), reverse=True)
            
            candidatas_con_roi = [señal for señal in todas_las_senales if señal.get("roi_tp") is not None]
            
            # 🧠 Loggear todas las señales (válidas y descartadas)
            def pasa_filtro_grupo(s):
                g = (s.get("grupo_cfg") or s.get("grupo") or "core").lower()
                if g in ["core", "core_cfg"]: g = "core"
                elif g in ["satelite", "satellite", "satelite_cfg", "satélite"]: g = "satelite"
                p = PARAMETROS_GRUPO[g]
                return (s["roi_tp"] >= p["roi_min"]) and (s["score"] >= p["score_min"])

            senales_validas = [s for s in todas_las_senales if pasa_filtro_grupo(s)]
            descartadas_por_roi_score += (len(todas_las_senales) - len(senales_validas))
            
            descartadas = len(todas_las_senales) - len(senales_validas)
            contadores_descartes["roi_bajo"] += descartadas

            # 🔒 Filtro adicional para evitar duplicaciones en pares abiertos con TP y SL ya activos
            pares_con_tp_sl = set()
            try:
                posiciones_abiertas_binance = posiciones_actuales
                ordenes_abiertas = ordenes_abiertas_actuales

                for p in posiciones_abiertas_binance:
                    if float(p.get('contracts', 0)) > 0:
                        symbol = normalizar_par(p['symbol']).upper()  # 💡 Aseguramos mayúsculas
                        ordenes = [o for o in ordenes_abiertas if normalizar_par(o['symbol']).upper() == symbol]
                        tiene_tp = any(o['type'] in ['LIMIT', 'TAKE_PROFIT_MARKET'] for o in ordenes)
                        tiene_sl = any(o['type'] == 'STOP_MARKET' for o in ordenes)
                        if tiene_tp and tiene_sl:
                            pares_con_tp_sl.add(symbol)
            except Exception as e:
                print(f"⚠️ Error al obtener posiciones y órdenes abiertas: {e}")

            # Filtrar señales válidas que NO estén en posición abierta
            n_prev = len(senales_validas)
            senales_validas = [
                s for s in senales_validas
                if normalizar_par(s['par']).upper() not in pares_con_tp_sl
            ]
            contadores_descartes["pares_con_tp_sl"] += (n_prev - len(senales_validas))

            for señal in senales_validas:
                print(f"🚦 {señal.get('par', '?')} | ROI: {señal.get('roi_tp', 0):.2f}% | Score: {señal.get('score', 0)} | Prioridad: {señal.get('prioridad', 0)} | Posicion: {señal.get('tipo', 0)}")
            
            if not senales_validas and candidatas_con_roi:
                # filtrar también por un mínimo de score duro
                candidatas_filtradas = [s for s in candidatas_con_roi if s["score"] >= PARAMETROS["score_minimo"]]
                if candidatas_filtradas:
                    mejor = max(candidatas_filtradas, key=lambda x: x['roi_tp'])
                    mejor['override'] = True
                    senales_validas.append(mejor)
                    print(f"⚙️ Override seguro: {mejor['par']} | ROI={mejor['roi_tp']:.2f}% | Score={mejor['score']}")


            # 🚫 Filtrar señales cuya posición ya está abierta (previene duplicados)
            pares_abiertos = {
                normalizar_par(p['symbol']).upper()
                for p in posiciones_abiertas_binance
                if float(p.get('contracts', 0)) > 0
            }

            n_prev = len(senales_validas)
            senales_validas = [
                s for s in senales_validas
                if normalizar_par(s['par']).upper() not in pares_abiertos
            ]
            contadores_descartes["pares_abiertos"] += (n_prev - len(senales_validas))

            # 🥇 Seleccionar las mejores 4 señales para ejecutar y limitar las ejecuciones
            top_señales = sorted(senales_validas, key=lambda x: x["prioridad"], reverse=True)
            
            limite_ordenes = max(0, 4 - contar_posiciones_abiertas_binance())
            print(f"🔐 Ejecutando máximo {limite_ordenes} señales nuevas...")
            ejecuciones_realizadas = 0
            
            print("\n📋 Lista completa de señales válidas:")
            if not senales_validas:
                print("❌ No hay señales válidas.")
            else:
                for señal in senales_validas:
                    print(f"🚦 {señal.get('par', '?')} | ROI: {señal.get('roi_tp', 0):.2f}% | Score: {señal.get('score', 0)} | Posicion: {señal.get('tipo', 0)}")

            print("🧾 Señales seleccionadas para ejecución:")
            for señal in top_señales:
                posiciones_abiertas_actuales = contar_posiciones_abiertas_binance()
                if posiciones_abiertas_actuales >= 4:
                    print(f"⛔ Límite total de 4 posiciones alcanzado (actuales: {posiciones_abiertas_actuales}, nuevas: {ejecuciones_realizadas}).")
                    break
                
                print(f"🔸 {señal['par']} | Score: {señal['score']} | ROI: {señal['roi_tp']:.2f}% | Monto: {señal.get('monto_usdt', 'N/A')} | Posicion: {señal.get('tipo', 0)}")
                
                campos_requeridos = ['par', 'tipo', 'entrada', 'tp', 'sl', 'roi_tp', 'roi_sl', 'score', 'grupo', 'monto_usdt', 'tipo_entrada']
                faltantes = [k for k in campos_requeridos if k not in señal]
                
                print(f"📋 Verificando campos de la señal: {señal['par']} → claves presentes: {list(señal.keys())}")

                if faltantes:
                    contadores_descartes["senial_incompleta"] += 1
                    print(f"⚠️ Señal incompleta descartada: faltan {faltantes} → {señal}")
                    continue

                # Validación tipo_orden
                tipo_orden_raw = str(señal.get('tipo_entrada', 'MARKET')).upper()
                if tipo_orden_raw not in ["MARKET", "LIMIT"]:
                    contadores_descartes["tipo_orden_invalido"] += 1
                    print(f"⚠️ tipo_orden inválido: {tipo_orden_raw} → {señal}")
                    continue

                
                # 🚫 Evitar ejecución si ya hay posición activa con TP y SL
                posiciones = posiciones_actuales
                ordenes_abiertas = ordenes_abiertas_actuales
                par_normalizado = normalizar_par(señal['par']).upper()
                # Validar si hay posición activa con TP y SL
                pos_activa = next((p for p in posiciones if normalizar_par(p['symbol']).upper() == par_normalizado and float(p.get("contracts", 0)) > 0), None)
                ordenes_del_par = [o for o in ordenes_abiertas if normalizar_par(o["symbol"]).upper() == par_normalizado]
                tiene_tp = any(o['type'] in ['LIMIT', 'TAKE_PROFIT_MARKET'] for o in ordenes_del_par)
                tiene_sl = any(o['type'] == 'STOP_MARKET' for o in ordenes_del_par)

                if pos_activa and tiene_tp and tiene_sl:
                    print(f"🚫 Ya existe una posición activa con TP y SL en {par_normalizado}. Orden ignorada.")
                    continue
                
                # 🚫 Verificación extra antes de ejecutar la señal
                ya_abierto = any(
                    normalizar_par(p["symbol"]).upper() == par_normalizado and float(p.get("contracts", 0)) > 0
                    for p in posiciones
                )

                if ya_abierto and tiene_tp and tiene_sl:
                    print(f"🚫 Se cancela ejecución: {par_normalizado} ya tiene posición con TP y SL activos.")
                    continue

                print(f"🚀 Ejecutando orden para {señal['par']}")
                
                # 🧠 Verificar si ya hay posición abierta en este par

                posiciones = posiciones_actuales
                par_binance = normalizar_par(señal['par'])
                pos_abierta = next((p for p in posiciones if p['symbol'] == par_binance and float(p.get('contracts', 0)) > 0), None)

                if pos_abierta:
                    tipo_abierta = 'LONG' if pos_abierta['side'].upper() == 'BUY' else 'SHORT'
                    if tipo_abierta == señal['tipo']:
                        precio_entrada_actual = float(pos_abierta['entryPrice'])
                        precio_actual = float(señal['entrada'])
                        avance = ((precio_actual - precio_entrada_actual) / precio_entrada_actual) * 100 if tipo_abierta == 'LONG' else ((precio_entrada_actual - precio_actual) / precio_entrada_actual) * 100
                        
                        if avance >= 1.5:
                            print(f"📈 {señal['par']} ya tiene posición abierta ({tipo_abierta}) y avanzó {avance:.2f}%. Aplicando ESCALADO.")
                            señal['monto_usdt'] *= 0.5
                        else:
                            print(f"⚠️ {señal['par']} ya tiene posición abierta, pero avance insuficiente para escalar.")
                            continue


                # Ejecutar orden real en Binance
                try:
                    atr = señal.get('atr', 0.01)
                    score = señal.get('score', 70)
                    roi_tp = señal.get('roi_tp', 5)
                    entrada = señal['entrada']
                    tipo = señal['tipo']
                    apalancamiento = señal['apalancamiento']

                    # Calcular ratio RR para pasarlo como hint
                    df = cargar_datos_y_indicadores(normalizar_par(señal["par"]))
                    ema20 = df["EMA_20"].iloc[-2]
                    ema50 = df["EMA_50"].iloc[-2]
                    adx = df["ADX"].iloc[-2]
                    rr_dinamico = calcular_rr_dinamico(score, adx, roi_tp, tipo, ema20, ema50)

                    # Opcional: dejar el TP y SL si querés mostrarlo antes de ejecutar, pero ya no es necesario validarlo acá
                    # 1) SL crudo
                    sl_raw = entrada - atr if tipo == "LONG" else entrada + atr

                    symbol_binance = normalizar_par(señal["par"])
                    symbol_ccxt = symbol_binance if symbol_binance.endswith(":USDT") else (symbol_binance + ":USDT")
                    tick_size = obtener_tick_size(exchange, symbol_ccxt)

                    # 2) SL ajustado a tick (conservador)
                    if tick_size:
                        sl = round_to_tick(sl_raw, tick_size, mode="down") if tipo == "LONG" else round_to_tick(sl_raw, tick_size, mode="up")
                    else:
                        sl = round(sl_raw, 6)  # fallback

                    # 3) sanity check (evita SL inválidos)
                    if sl is None or sl <= 0:
                        continue
                    if tipo == "LONG" and sl >= entrada:
                        continue
                    if tipo == "SHORT" and sl <= entrada:
                        continue

                    # 4) TP usando el SL ya ajustado
                    tp = calcular_tp_por_riesgo_ajustado(
                        entrada, sl, tipo,
                        ratio=rr_dinamico,
                        roi_maximo_pct=20,
                        apalancamiento=apalancamiento,
                        tick_size=tick_size
                    )

                    señal['sl'] = sl
                    señal['tp'] = tp
                    
                    print(f"🎯 TP dinámico para {señal['par']}: {señal['tp']}")
                    print(f"🛡️ SL dinámico para {señal['par']}: {señal['sl']}")
                    
                    par_normalizado = normalizar_par(señal["par"]).upper()
                    ya_abierto = any(
                        normalizar_par(p["symbol"]).upper() == par_normalizado and float(p.get("contracts", 0)) > 0
                        for p in posiciones_actuales
                    )

                    if ya_abierto:
                        print(f"⛔ Ya hay posición activa en {par_normalizado}. No se ejecuta de nuevo.")
                        continue
                              
                    print(f"🎯 Intentando ejecutar señal: {señal['par']} | Score: {señal['score']}")
                    
                    # 🚫 Validación crítica de TP y SL (esto queda igual)
                    if (not isinstance(señal['tp'], (int, float)) or señal['tp'] <= 0 or
                        not isinstance(señal['sl'], (int, float)) or señal['sl'] <= 0):
                        print(f"❌ Descartando señal por TP/SL inválido: {señal['par']} | TP={señal['tp']} | SL={señal['sl']}")
                        continue

                    if señal["score"] < PARAMETROS["score_minimo"]:
                        print(f"🛑 Bloqueo hard: score {señal['score']} < {PARAMETROS['score_minimo']} en {señal['par']}. No se ejecuta.")
                        continue

                    if MODO_EJECUCION == "sim":
                        # OJO: la señal ya se registró en sim_signals.csv dentro de estrategia.py
                        # con executed=1 cuando fue considerada "mejor señal".
                        print(f"🧪 [SIM] Señal registrada pero NO ejecutada en Binance: {señal['par']} | ROI={señal['roi_tp']} | Score={señal['score']}")
                        senales_ejecutadas.append(señal)  # Para las estadísticas del ciclo
                        continue
                    
                    resultado = ejecutar_orden_market(
                        par=señal['par'],
                        tipo=señal['tipo'],
                        atr=señal['atr'],
                        monto_usdt=señal['monto_usdt'],
                        entrada=señal['entrada'],
                        price=señal['entrada'],
                        tipo_orden=tipo_orden_raw,
                        tp=señal['tp'],
                        sl=señal['sl'],
                        score=señal['score'],
                        roi_tp=señal['roi_tp'],
                        roi_sl=señal['roi_sl'],
                        grupo=señal['grupo']
                    )

                    if resultado == "descartada":
                        print(f"⚠️ Orden descartada para {señal['par']} — motivo detectado en ejecución.")
                        posiciones_abiertas_actuales = contar_posiciones_abiertas_binance()
                        if posiciones_abiertas_actuales >= 4:
                            print(f"⛔ Límite de posiciones alcanzado tras descarte. Cortando ejecuciones.")
                            break
                        continue

                    if isinstance(resultado, dict) and resultado.get("status") == "ejecutada":
                        señal["entrada"] = resultado["precio_real"]
                        señal["roi_tp"] = resultado["roi_tp_real"]
                        señal["roi_sl"] = resultado["roi_sl_real"]
                        señal["tp"] = resultado.get("tp_efectivo", señal["tp"])
                        señal["sl"] = resultado.get("sl_efectivo", señal["sl"])
                        ejecuciones_realizadas += 1
                        print(f"✅ Orden ejecutada correctamente en {señal['par']}")

                        guardar_posicion_abierta({
                            "par": señal['par'],
                            "tipo": señal['tipo'],
                            "precio_entrada": señal['entrada'],
                            "tp": señal['tp'],
                            "sl": señal['sl'],
                            "roi_tp": round(señal['roi_tp'], 2) if isinstance(señal['roi_tp'], (int, float)) else None,
                            "roi_sl": round(señal['roi_sl'], 2) if isinstance(señal['roi_sl'], (int, float)) else None,
                            "score": señal['score'],
                            "entrada": señal['entrada'],
                            "monto_usdt": señal['monto_usdt'],
                            "cantidad": señal.get("qty") if señal['entrada'] else "N/A",
                            "estado": "ABIERTA",
                            "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        })
                        posiciones_abiertas = contar_posiciones_abiertas_binance()
                        senales_ejecutadas.append(señal)
                        if MODO_EJECUCION != "sim": 
                            enviar_resumen_posiciones_abiertas(binance_auth, exchange)
                        symbol_binance = normalizar_par(señal["par"])
                        df = cargar_datos_y_indicadores(symbol_binance)
                        adx = df["ADX"].iloc[-2]
                        par = señal["par"]
                        tp = señal["tp"]
                        sl = señal["sl"]
                        precio_actual = float(señal['entrada'])
                        
                        # Guardar valores iniciales al abrir posición
                        datos_iniciales = {
                            "symbol": normalizar_par(par),
                            "tipo": tipo,
                            "entrada": entrada,
                            "precio_actual": precio_actual,
                            "tp": tp,
                            "sl": sl,
                            "score_inicial": score,
                            "roi_inicial": roi_tp,
                            "adx_inicial": adx,
                            "hora_entrada": datetime.now().strftime("%H:%M:%S")
                        }

                        try:
                            df_ini = pd.read_csv("posiciones_iniciales.csv")
                            df_ini["symbol"] = df_ini["symbol"].astype(str).str.strip().str.upper()
                            df_ini = df_ini[df_ini["symbol"] != normalizar_par(par)]
                            df_ini = pd.concat([df_ini, pd.DataFrame([datos_iniciales])], ignore_index=True)
                        except FileNotFoundError:
                            df_ini = pd.DataFrame([datos_iniciales])

                        df_ini.to_csv("posiciones_iniciales.csv", index=False)
                        print(f"🧾 Guardados valores iniciales en CSV para {par}")

                        
                        loggear_senal(
                            score=señal['score'],
                            roi_tp=señal['roi_tp'],
                            roi_sl=señal['roi_sl'],
                            par=señal['par'],
                            tipo=señal['tipo'],
                            grupo=señal['grupo']
                        )
                        
                    if resultado == "descartada":
                        print(f"⚠️ Orden descartada para {señal['par']} — motivo detectado en ejecución.")
                        continue
                    
                except Exception as e:
                    print(f"❌ Error al ejecutar orden en {señal['par']}: {e}")

                time.sleep(2)
                
            if not senales_ejecutadas:
                print("⚠️ No se ejecutaron señales en este ciclo.")

            # ⏳ Tiempo de espera dinámico (en segundos)
            tiempo_espera = 600  # podés moverlo a PARAMETROS si querés modificarlo fácilmente
            minutos = int(tiempo_espera // 60)

            # 📉 Evaluar operaciones cerradas y mostrar ROI del ciclo
            roi_total = calcular_y_mostrar_roi_proyectado(top_señales)

            # 📋 Mostrar resumen de señales ejecutadas
            mostrar_resumen_senales_ejecutadas(senales_ejecutadas)
            
            posiciones = posiciones_actuales
            for pos in posiciones:
                if float(pos.get('contracts', 0)) <= 0:
                    continue

                symbol_binance = pos["symbol"]
                side = pos["side"].lower()
                tipo = "LONG" if side in ["buy", "long"] else "SHORT"
                entrada = float(pos["entryPrice"])
                precio_actual = float(pos["markPrice"])
                par_humano = desnormalizar_par(symbol_binance)

                try:
                    df = cargar_datos_y_indicadores(symbol_binance)
                except Exception as e:
                    print(f"❌ Error cargando datos para {symbol_binance}: {e}")
                    continue
                
                if df is None or len(df) < 50:
                    print(f"⚠️ Datos insuficientes para {symbol_binance}, saltando evaluación.")
                    continue
                
                if not precio_actual or not entrada or precio_actual <= 0 or entrada <= 0:
                    print(f"⚠️ Precio inválido en {symbol_binance} → Entrada: {entrada} | Actual: {precio_actual}")
                    continue

                hora_entrada = pos.get("updateTime", 0)  # timestamp en ms
                if hora_entrada:
                    dt_entrada = datetime.fromtimestamp(int(hora_entrada) / 1000)
                    minutos_abierto = (datetime.now() - dt_entrada).total_seconds() / 60
                else:
                    minutos_abierto = None

                decision = evaluar_posicion_abierta(symbol_binance, df, tipo, entrada, precio_actual, minutos_abierto)

                print(f"🤖 Evaluación dinámica para {symbol_binance} → Acción: {decision['accion']} | Motivo: {decision['motivo']}")

                if decision["accion"] == "cerrar":
                    #cerrar_posicion(symbol_binance, umbral_roi=-5, tiempo_max_min=90)
                    enviar_mensaje_telegram(f"🔴 Se recomienda hacer cierre anticipado de {par_humano} sugerido por análisis técnico: {decision['motivo']}")

                    if senales_validas:
                        nueva = senales_validas.pop(0)
                        print(f"🔁 Ejecutando nueva señal en reemplazo: {nueva['par']} | ROI: {nueva['roi_tp']}% | Score: {nueva['score']}")
                        top_señales.append(nueva)
                        break


                elif decision["accion"] == "reforzar":
                    print(f"📈 Reforzar sugerido para {par_humano}: {decision['motivo']}")
            
            total_pares_analizados = len(pares_core) + len(pares_satelite)
            total_señales_analizadas = sum(len(señal) for señal in resultados if isinstance(señal, list))

            # 📊 Imprimir total analizados y overrides detectados
            print(f"🤖 Total pares analizados: {total_pares_analizados}")
            print(f"⭐ Overrides detectados: {len(candidatas_extra)}, ejecutados: {sum(1 for señal in top_señales if señal in candidatas_extra)}\n")

            proximo_ciclo = datetime.now() + timedelta(minutes=10)
            mensaje_resumen = (
                f"📊 Resumen del ciclo:\n"
                f"Total de pares analizados: {total_pares_analizados}\n"
                f"Señales con análisis técnico generado: {total_señales_analizadas}\n"
                f"Señales evaluadas: {len(candidatas_originales)}\n"
                f"Señales válidas (Score ≥ 30 y ROI ≥ 0.5): {len(senales_validas)}\n"
                f"Descartadas por ROI o Score bajo: {descartadas_por_roi_score}\n"
                f"Señales ejecutadas: {len(senales_ejecutadas)}"
            )
            print(f"✅ Ciclo finalizado. Esperando {minutos} minutos para el siguiente ciclo...")
            print(f"🕒 Próximo ciclo a las {proximo_ciclo.strftime('%H:%M:%S')}")
            print("📉 Resumen de señales descartadas:")
            motivos_descartes = "\n📋 Descartes detallados:\n"
            for motivo, cantidad in sorted(contadores_descartes.items(), key=lambda x: x[1], reverse=True):
                if cantidad > 0:
                    print(f"- {motivo}: {cantidad}")
                    motivos_descartes += f"- {motivo.replace('_', ' ').capitalize()}: {cantidad}\n"
            
            mensaje_resumen += motivos_descartes
            
            if MODO_EJECUCION != "sim":         
                enviar_mensaje_telegram(mensaje_resumen)
            limpiar_ordenes_residuales()
            
            if MODO_EJECUCION != "sim": 
                try:
                    enviar_resumen_posiciones_abiertas(binance_auth, exchange)
                except Exception as e:
                    print(f"⚠️ Error al enviar resumen de posiciones abiertas: {e}")

            for motivo in contadores_descartes.keys():
                contadores_descartes[motivo] = 0
            time.sleep(600)


    except KeyboardInterrupt:
        print("\n🛑 Bot detenido manualmente con Ctrl+C")
        if MODO_EJECUCION != "sim": 
            enviar_mensaje_telegram("🛑 Bot Kraken detenido manualmente por el usuario.")

if __name__ == "__main__":
    # Idea para monitorear las posiciones cada minuto, por ahora no ponerlo -->threading.Thread(target=monitorear_posiciones, daemon=True).start()
    run_bot()
    
