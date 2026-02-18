# Estrategia Module

import traceback
import pandas as pd
import ccxt
#from ml_model import predecir_probabilidad, get_threshold
from data_lake import read_candles, get_ml_ready, upsert_features_from_candles, write_candles, WINDOW, LOOKBACK_EXTRA
from indicadores import (
	agregar_indicadores,
	calcular_score_tecnico,
	calcular_tp_por_riesgo_ajustado,
	obtener_tick_size,
	ta_adx,
	es_mercado_estancado,
	validar_sl_tp,
	resample_ohlc,
)
from validaciones import (
	confirmar_multitimeframe_dinamico,
	es_señal_tardia,
)
from config import MODO_EJECUCION, PARAMETROS, PARES, PARAMETROS_DINAMICOS_ACTUALES
from binance_client import exchange, binance_auth, determinar_porcentaje_inversion
from logs import guardar_log_ejecucion, guardar_log_descartes, guardar_simulacion_senal
from utils import calcular_roi_tp_sl, normalizar_par, desnormalizar_par, determinar_apalancamiento, round_to_tick, round_qty_to_step
from data_manager import obtener_ticker, obtener_ohlcv

markets = binance_auth.load_markets()
symbols_futuros = set(markets.keys())

def to_ccxt_futures_symbol(par: str) -> str:
    """
    Convierte 'BTC/USDT' o 'BTCUSDT' -> 'BTC/USDT:USDT' (formato CCXT futures)
    """
    sym = normalizar_par(par)          # BTCUSDT
    sym = desnormalizar_par(sym)       # BTC/USDT
    if not sym.endswith(":USDT"):
        sym = sym + ":USDT"            # BTC/USDT:USDT
    return sym

pares_core = [par for par in PARES["core"] if to_ccxt_futures_symbol(par) in symbols_futuros]
pares_satelite = [par for par in PARES["satelite"] if to_ccxt_futures_symbol(par) in symbols_futuros]

def obtener_filtros_qty(exchange, symbol_ccxt):
	"""
	Extrae filtros de cantidad para Binance Futures desde CCXT:
	- step_size: paso mínimo de qty (LOT_SIZE / MARKET_LOT_SIZE)
	- min_qty: cantidad mínima
	- max_qty: cantidad máxima (si está)
	- min_notional: notional mínimo (si existe)
	
	Retorna: (step_size, min_qty, max_qty, min_notional)
	"""
	# Asegurar markets cargados
	if not getattr(exchange, "markets", None):
		exchange.load_markets()

	# Normalizar símbolo: si viene spot, intentar futures ":USDT"
	sym = symbol_ccxt
	if sym not in exchange.markets and (sym + ":USDT") in exchange.markets:
		sym = sym + ":USDT"

	market = exchange.market(sym)
	info = market.get("info", {})
	filters = info.get("filters", [])

	step_size = None
	min_qty = None
	max_qty = None
	min_notional = None

	# Helpers
	def _to_float(x):
		try:
			return float(x)
		except Exception:
			return None

	# 1) Buscar LOT_SIZE y MARKET_LOT_SIZE
	lot = None
	mlot = None
	for f in filters:
		ft = f.get("filterType")
		if ft == "LOT_SIZE":
			lot = f
		elif ft == "MARKET_LOT_SIZE":
			mlot = f

	# Preferimos MARKET_LOT_SIZE si existe (más real para market orders)
	chosen = mlot or lot
	if chosen:
		step_size = _to_float(chosen.get("stepSize"))
		min_qty = _to_float(chosen.get("minQty"))
		max_qty = _to_float(chosen.get("maxQty"))

	# 2) MIN_NOTIONAL (no siempre aparece igual según endpoint)
	for f in filters:
		if f.get("filterType") == "MIN_NOTIONAL":
			# En spot suele venir minNotional; en algunos casos notional
			min_notional = _to_float(f.get("minNotional")) or _to_float(f.get("notional"))
			break

	# 3) Fallbacks desde CCXT (si no vienen en info.filters)
	# (No siempre están completos, pero mejor que nada)
	if min_qty is None:
		min_qty = market.get("limits", {}).get("amount", {}).get("min")
	if max_qty is None:
		max_qty = market.get("limits", {}).get("amount", {}).get("max")
	# min_notional no siempre está en CCXT limits, lo dejamos si no apareció

	return step_size, min_qty, max_qty, min_notional

def snapshot_indicadores(df):
	"""
	Snapshot de indicadores en la vela de señal (df.iloc[-2]).
	Devuelve dict con claves estables tipo 'ind_ema_9', 'ind_adx_14', etc.
	"""
	row = df.iloc[-2]

	# Columna real en df -> columna que querés guardar en sim_signals
	MAP = {
		"EMA_9": "ind_ema_9",
		"EMA_21": "ind_ema_21",
		"EMA_50": "ind_ema_50",
		"EMA_100": "ind_ema_100",
		"EMA_200": "ind_ema_200",

		# RSI: en tu df existe RSI (y también RSI14). Usamos RSI para mantener consistencia
		"RSI": "ind_rsi",

		# ADX/ATR “14” existen en tu df como ADX14 / ATR14
		"ADX14": "ind_adx_14",
		"ATR14": "ind_atr_14",

		# MACD
		"MACD": "ind_macd",
		"MACD_signal": "ind_macd_signal",
		"MACD_hist": "ind_macd_hist",

		# Bollinger
		"BB_MID20": "ind_bb_mid20",
		"BB_UPPER20": "ind_bb_upper20",
		"BB_LOWER20": "ind_bb_lower20",
		"BB_WIDTH20": "ind_bb_width20",

		# Volumen / velas / retornos / slope
		"VOLUME_REL": "ind_volume_rel",
		"BODY": "ind_body",
		"UPPER_WICK": "ind_upper_wick",
		"LOWER_WICK": "ind_lower_wick",
		"RET_1": "ind_ret_1",
		"RET_4": "ind_ret_4",
		"EMA20_SLOPE": "ind_ema20_slope",
	}

	extras = {}
	for col_df, col_out in MAP.items():
		if col_df in df.columns:
			v = row[col_df]
			extras[col_out] = float(v) if pd.notna(v) else None
		else:
			extras[col_out] = None

	return extras

def cargar_datos_y_indicadores(par):
	try:
		symbol = normalizar_par(par)

		# 1) Lee SOLO la cola necesaria (ventana + margen para EMAs/ATR/RSI)
		win = WINDOW.get(("week", "15m"), 800)
		max_rows = win + LOOKBACK_EXTRA
		df_csv = read_candles(symbol, "15m", store="week", max_rows=max_rows)

		# 2) Backfill puntual si faltan velas mínimas
		if len(df_csv) < 672:
			raw = obtener_ohlcv(exchange, symbol, timeframe="15m", limit=700, cache_tiempo=0)
			df_csv = pd.DataFrame(raw, columns=["open_time","open","high","low","close","volume"])
			write_candles(symbol, "15m", df_csv, store="week")
			upsert_features_from_candles(symbol, "15m", store="week")
			# re-lee sólo la cola tras escribir
			df_csv = read_candles(symbol, "15m", store="week", max_rows=max_rows)

		if df_csv.empty:
			return None

		# 3) Limpieza + índice temporal
		df = df_csv.rename(columns={"open_time":"timestamp"})
		df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
		df.set_index("timestamp", inplace=True)
		for col in ("open","high","low","close","volume"):
			df[col] = pd.to_numeric(df[col], errors="coerce")
		df.dropna(subset=["open","high","low","close"], inplace=True)
		if "volume" not in df.columns or df["volume"].isnull().all():
			df["volume"] = 0

		# 4) Indicadores
		df = agregar_indicadores(df).dropna()
		if df.empty:
			return None

		cols = ["RSI","RSI14","ATR","ATR14","ADX","ADX14",
				"BB_middle","BB_MID20","BB_upper","BB_UPPER20","BB_lower","BB_LOWER20","BB_WIDTH20",
				"VOLUME_SMA20","VOLUME_REL","BODY","UPPER_WICK","LOWER_WICK","RET_1","RET_4","EMA20_SLOPE"]
		missing = [c for c in cols if c not in df.columns]
		if missing:
			raise ValueError(f"Faltan columnas de indicadores: {missing}")

		win = WINDOW.get(("week", "15m"), 800)
		# ⛔ Antes: df = df.tail(win).reset_index()
		# ✅ Mantener DatetimeIndex y, si querés, guardar una copia de la columna timestamp
		df = df.tail(win).copy()
		df["timestamp"] = df.index
		return df

	except ccxt.NetworkError as e:
		print(f"❌ Network error while fetching OHLCV data for {par}: {e}")
		return None
	except ccxt.ExchangeError as e:
		print(f"❌ Exchange error while fetching OHLCV data for {par}: {e}")
		return None
	except Exception as e:
		print(f"❌ Error inesperado al cargar datos para {par}: {e}")
		return None

#def obtener_prob_ml(par):
	#"""
	#Usa el Data Lake para cargar las últimas velas + features de 15m
	#y calcula la probabilidad ML de que la señal sea buena.
	#"""
	#try:
		#symbol_binance = normalizar_par(par)
		# Tomamos velas 15m, store="week" (que es lo que usaste para entrenar)
		#df_ml = get_ml_ready(symbol_binance, "15m", store="week", max_rows=500)
		#if df_ml is None or df_ml.empty:
			#print(f"⚠️ ML: sin datos ml_ready para {par}")
			#return None, None

		# Última fila cerrada
		#row = df_ml.iloc[-2]
		#p = predecir_probabilidad(row)
		#thr = get_threshold()
		#print(f"🧠 ML {par}: prob={p:.4f}, thr={thr:.4f}")
		#return p, thr

	#except Exception as e:
		#print(f"⚠️ Error en obtener_prob_ml para {par}: {e}")
		#return None, None

def reanalizar_par_abierto(par, tipo):
	"""
	Analiza un par abierto sin descartar por ROI o score, útil para gestión de TP/SL.
	"""
	try:
		symbol_binance = normalizar_par(par)
		df = cargar_datos_y_indicadores(symbol_binance)
		if df is None or df.empty:
			return None
		
		close = df["close"].iloc[-2]
		adx = df["ADX"].iloc[-2]
		df_1h = resample_ohlc(df, "1h")
		df_4h = resample_ohlc(df, "4h")
		orderbook = exchange.fetch_order_book(symbol_binance)
		bid = orderbook['bids'][0][0] if orderbook['bids'] else None
		ask = orderbook['asks'][0][0] if orderbook['asks'] else None   
		spread = ask - bid
		spread_ratio = spread / close
		symbol_ccxt = to_ccxt_futures_symbol(par)
		tick_size = obtener_tick_size(exchange, symbol_ccxt)
		precio_limit = ask if tipo == "LONG" else bid
		if tick_size:
			precio_limit = round_to_tick(precio_limit, tick_size, mode="up") if tipo == "LONG" else round_to_tick(precio_limit, tick_size, mode="down")
		precio_entrada = close if spread_ratio <= PARAMETROS['spread_maximo'] else precio_limit
		atr = df["ATR"].iloc[-2]
		score = calcular_score_tecnico(df, tipo, df_1h=df_1h, df_4h=df_4h, par=par) 
		apalancamiento = determinar_apalancamiento(score, tipo, atr)
		sl_raw = precio_entrada - atr if tipo == "LONG" else precio_entrada + atr
		if tick_size:
			sl = round_to_tick(sl_raw, tick_size, mode="down") if tipo == "LONG" else round_to_tick(sl_raw, tick_size, mode="up")
		else:
			sl = round(sl_raw, 6)

		tp = calcular_tp_por_riesgo_ajustado(
			precio_entrada,
			sl,
			tipo,
			ratio=1.5,
			roi_maximo_pct=20,
			apalancamiento=apalancamiento,
			tick_size=tick_size
		)
		roi_tp, roi_sl = calcular_roi_tp_sl(tipo, precio_entrada, tp, sl, apalancamiento)

		return {
			"score": score,
			"roi_tp": roi_tp,
			"roi_sl": roi_sl,
			"tp": tp,
			"sl": sl,
			"atr": atr,
			"adx": adx,
			"precio_actual": close
		}

	except Exception as e:
		print(f"⚠️ Error en reanalizar_par_abierto para {par}: {e}")
		return None

def analizar_par(par, volumen_minimo_24h, score_minimo_externo, saldo_falso_usdt, grupo_cfg=None):
	# Definido fuera del try para que nunca quede "posiblemente no asignado"
	grupo_par = 'DESCONOCIDO'
 
	try:
		print(f"🔍 Analizando {par}...")
		symbol_binance = normalizar_par(par)
		symbol_ccxt = to_ccxt_futures_symbol(par)
		tick_size = obtener_tick_size(exchange, symbol_ccxt)
		grupo_par = (grupo_cfg or ('CORE' if par in pares_core else 'SATELITE')).upper()

		ticker = obtener_ticker(exchange, symbol_binance)
		orderbook = exchange.fetch_order_book(symbol_ccxt)

		price = float(ticker.get('last') or 0)
		bid = float(orderbook['bids'][0][0]) if orderbook['bids'] else None
		ask = float(orderbook['asks'][0][0]) if orderbook['asks'] else None
		volume_24h = float(ticker.get('quoteVolume') or 0)

		print(f"📊 Ticker {symbol_binance} → Precio: {price}, Bid: {bid}, Ask: {ask}, Vol 24h: {volume_24h}")

		# --- Filtro precio/spread básico ---
		if not price or price <= 0 or bid is None or ask is None or bid == 0 or ask == 0:
			guardar_log_descartes(
				par,
				0.0,
				0.0,
				0.0,
				0.0,
				"Precio inválido o spread nulo",
				grupo=grupo_par,
				etapa="pre-filtros",
				extra={
					"price": price,
					"bid": bid,
					"ask": ask,
					"volume_24h": volume_24h,
				},
			)
			return [], "precio"

		# --- Filtro volumen 24h ---
		if volume_24h < volumen_minimo_24h:
			guardar_log_descartes(
				par,
				0.0,
				0.0,
				0.0,
				0.0,
				"Volumen 24h insuficiente",
				grupo=grupo_par,
				etapa="pre-filtros",
				extra={
					"volume_24h": volume_24h,
					"volumen_minimo_24h_cfg": volumen_minimo_24h,
				},
			)
			return [], "volumen_24h"

		# --- Datos e indicadores ---
		df = cargar_datos_y_indicadores(symbol_binance)
		if df is None or df.isnull().values.any() or len(df) < 20:
			if df is None:
				motivo_descarte = "DF_None"
			elif df.isnull().values.any():
				motivo_descarte = "NaN_en_datos"
			elif len(df) < 20:
				motivo_descarte = "insuficientes_velas"
			else:
				motivo_descarte = "datos_invalidos"

			guardar_log_descartes(par, 0.0, 0.0, 0.0, 0.0, motivo_descarte)
			return [], motivo_descarte

		# --- Filtro ML ---
		prob_ml, thr_ml = None, None
		#prob_ml, thr_ml = obtener_prob_ml(par)
		#if prob_ml is None:
			#print(f"ℹ️ ML no disponible para {par}, solo análisis técnico.")
		#else:
			#if prob_ml < thr_ml:
				#guardar_log_descartes(
					#par,
					#0.0,
					#0.0,
					#0.0,
					#0.0,
					#f"ML prob baja ({prob_ml:.3f} < {thr_ml:.3f})",
					#grupo=grupo_par,
					#etapa="ml_filter",
					#ml_prob=float(prob_ml),
					#extra={"ml_threshold": float(thr_ml)},
				#)
				#return [], "ml_prob_baja"

		mejor_señal = []

		adx_actual = df['ADX'].iloc[-2]
		atr = df['ATR'].iloc[-2]
		close = df['close'].iloc[-2]

		spread = ask - bid
		spread_ratio = spread / close

		if spread_ratio > PARAMETROS['spread_maximo']:
			guardar_log_descartes(par, 0.0, 0.0, adx_actual, atr, f"Spread alto {spread_ratio*100:.2f}%")
			return [], "spread"

		volumen_actual = df['volume'].iloc[-2]
		volumen_promedio = df['volume'].rolling(20).mean().iloc[-2]

		df_1h = resample_ohlc(df, "1h")
		df_4h = resample_ohlc(df, "4h")

		if volumen_promedio > 0 and volumen_actual < volumen_promedio * PARAMETROS["volumen_ratio_minimo"]:
			guardar_log_descartes(
				par,
				0.0,
				0.0,
				0.0,
				0.0,
				"Volumen actual bajo",
				tipo=None,
				grupo=grupo_par,
				etapa="volumen_actual",
				ml_prob=None,
				extra={
					"volumen_actual": volumen_actual,
					"volumen_promedio_20": volumen_promedio,
					"ratio_minimo_cfg": float(PARAMETROS["volumen_ratio_minimo"]),
				},
			)
			return [], "volumen_actual"

		# ==========================================================
		# LOOP PRINCIPAL: LONG / SHORT
		# ==========================================================
		for tipo in ['LONG', 'SHORT']:

			# --- Filtro señal tardía ---
			if es_señal_tardia(df, tipo):
				guardar_log_descartes(
					par,
					0.0,
					0.0,
					adx_actual if adx_actual is not None else 0.0,
					atr if atr is not None else 0.0,
					"Señal tardía (RSI/ATR/EMA)",
					tipo=tipo,
					grupo=grupo_par,
					etapa="senal_tardia",
					ml_prob=None,
					extra={},
				)
				print(f"⛔ {par} {tipo} descartado en senal_tardia (antes de score)")
				continue

			# --- Multiframe básico disponible ---
			if (
				df_1h is None or df_4h is None or
				"EMA_20" not in df_1h.columns or "EMA_50" not in df_1h.columns or
				"EMA_20" not in df_4h.columns or "EMA_50" not in df_4h.columns
			):
				guardar_log_descartes(
					par,
					0.0,
					0.0,
					adx_actual if adx_actual is not None else 0.0,
					atr if atr is not None else 0.0,
					"Multiframe inválido o incompleto",
					tipo=tipo,
					grupo=grupo_par,
					etapa="multiframe",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"df_1h_is_none": df_1h is None,
						"df_4h_is_none": df_4h is None,
						"df_1h_has_ema20": (df_1h is not None and "EMA_20" in df_1h.columns),
						"df_1h_has_ema50": (df_1h is not None and "EMA_50" in df_1h.columns),
						"df_4h_has_ema20": (df_4h is not None and "EMA_20" in df_4h.columns),
						"df_4h_has_ema50": (df_4h is not None and "EMA_50" in df_4h.columns),
					},
				)
				print(f"⛔ {par} {tipo} descartado en multiframe (df_1h={df_1h is None}, df_4h={df_4h is None})")
				continue

			# --- Tendencia 4h a favor del tipo ---
			ema20_4h = df_4h["EMA_20"].iloc[-2]
			ema50_4h = df_4h["EMA_50"].iloc[-2]

			if (tipo == "LONG" and ema20_4h < ema50_4h) or (tipo == "SHORT" and ema20_4h > ema50_4h):
				guardar_log_descartes(
					par, 0.0, 0.0, adx_actual, atr,
					"tendencia_4h_en_contra",
					tipo=tipo, grupo=grupo_par, etapa="tendencia_4h"
				)
				continue

			# --- Tipo de entrada y precio ---
			entrada_tipo = "LIMIT" if spread_ratio > PARAMETROS['spread_umbral_limit'] else "MARKET"

			# Precio base LIMIT
			precio_limit = ask if tipo == "LONG" else bid

			# Ajuste a tick SOLO si es LIMIT
			if tick_size and entrada_tipo == "LIMIT":
				precio_limit = (
					round_to_tick(precio_limit, tick_size, mode="up")
					if tipo == "LONG"
					else round_to_tick(precio_limit, tick_size, mode="down")
				)

			# Precio final de entrada
			precio_entrada = close if entrada_tipo == "MARKET" else precio_limit
			atr = df["ATR"].iloc[-2]
			
			step_size, min_qty, max_qty, min_notional = obtener_filtros_qty(exchange, symbol_ccxt)
   
			# --- Monto a invertir ---
			porcentaje = determinar_porcentaje_inversion()
			monto_usdt = round(saldo_falso_usdt * porcentaje, 2)

			qty_raw = monto_usdt / precio_entrada
			qty = round_qty_to_step(qty_raw, step_size)

			# Validaciones duras (si no pasa, descartás señal)
			if min_qty and qty < min_qty:
				guardar_log_descartes(
					par,
					0.0,
					0.0,
					adx_actual,
					atr,
					f"qty<{min_qty}",
					tipo=tipo,
					grupo=grupo_par,
					etapa="qty_filter"
				)
				continue

			notional = qty * precio_entrada
			if min_notional and notional < min_notional:
				guardar_log_descartes(
					par,
					0.0,
					0.0,
					adx_actual,
					atr,
					f"notional<{min_notional}",
					tipo=tipo,
					grupo=grupo_par,
					etapa="qty_filter"
				)
				continue
			# --- Score, apalancamiento, SL/TP ---
			score = calcular_score_tecnico(df, tipo, df_1h=df_1h, df_4h=df_4h, par=par) 
			apalancamiento = determinar_apalancamiento(score, tipo, atr)
			sl_raw = precio_entrada - atr if tipo == "LONG" else precio_entrada + atr
			if tick_size:
				sl = round_to_tick(sl_raw, tick_size, mode="down") if tipo == "LONG" else round_to_tick(sl_raw, tick_size, mode="up")
			else:
				sl = round(sl_raw, 6)

			tp = calcular_tp_por_riesgo_ajustado(
				precio_entrada,
				sl,
				tipo,
				ratio=1.5,
				roi_maximo_pct=20,
				apalancamiento=apalancamiento,
				tick_size=tick_size
			)
			roi_tp, roi_sl = calcular_roi_tp_sl(tipo, precio_entrada, tp, sl, apalancamiento)
			rr_chk, roi_tp_chk = validar_sl_tp(
				precio_entrada,
				sl,
				tp,
				tipo,
				apalancamiento,
				roi_cap_pct=20,
			)

			if rr_chk < 1.0 - 0.02 or roi_tp_chk > 20.0 + 0.05:
				print(f"❌ RR/ROI inválidos RR={rr_chk:.2f} ROI_TP={roi_tp_chk:.2f}%")
				guardar_log_descartes(
					par,
					roi_tp_chk,
					score,
					adx_actual,
					atr,
					"RR/ROI inválidos",
					tipo=tipo,
					grupo=grupo_par,
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					etapa="analisis_tecnico",
					extra={
						"rr_chk": rr_chk,
						"precio_entrada": precio_entrada,
						"tp": tp,
						"sl": sl,
						"spread_ratio": float(spread_ratio),
					},
				)
				continue

			if score is None or roi_tp is None:
				print(f"❌ Score o ROI no disponible para {par} ({tipo}) → se descarta señal.")
				guardar_log_descartes(
					par,
					float(roi_tp) if roi_tp is not None else 0.0,
					float(score) if score is not None else 0.0,
					adx_actual,
					atr,
					"Score o ROI es None",
					tipo=tipo,
					grupo=grupo_par,
					etapa="analisis_tecnico",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"score_raw": score,
						"roi_tp_raw": roi_tp,
					},
				)
				continue

			# Icono inicial por ROI
			icono = "💎" if roi_tp >= 30 else "🟡" if roi_tp >= 10 else "🔹"

			if precio_entrada is None or precio_entrada <= 0:
				print(f"❌ Precio inválido detectado justo antes de crear la señal: {par} ({tipo})")
				guardar_log_descartes(
					par,
					float(roi_tp) if roi_tp is not None else 0.0,
					float(score) if score is not None else 0.0,
					adx_actual if adx_actual is not None else 0.0,
					atr if atr is not None else 0.0,
					"Precio inválido en pre-ejecución",
					tipo=tipo,
					grupo=grupo_par,
					etapa="pre_ejecucion",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"precio_entrada": float(precio_entrada) if precio_entrada is not None else None,
						"bid": float(bid) if bid is not None else None,
						"ask": float(ask) if ask is not None else None,
						"spread_ratio": float(spread_ratio),
					},
				)
				continue

			# --- Construcción de la señal base ---
			señal = {
				'par': par,
				'tipo': tipo,
				'entrada': precio_entrada,
				'tp': tp,
				'sl': sl,
				'roi_tp': roi_tp,
				'roi_sl': roi_sl,
				'atr': atr,
				'apalancamiento': apalancamiento,
				'score': score,
				'adx': adx_actual,
				'grupo': grupo_par,
				'monto_usdt': monto_usdt,
				'tipo_entrada': entrada_tipo,
				'precio_limit': precio_limit if entrada_tipo == 'LIMIT' else None,
				'prioridad': round(score * roi_tp, 2),
				'override': False,
				'icono': icono,
				'ml_prob': float(prob_ml) if prob_ml is not None else None,
				'qty': float(qty),
				'qty_raw': float(qty_raw),
				'notional': float(notional),
				'step_size': float(step_size) if step_size else None,
				'min_notional': float(min_notional) if min_notional else None,
			}
   
			indicadores_extra = snapshot_indicadores(df)

			# --- Clasificación por tipo de señal ---
			if roi_tp >= 20 and score >= 60:
				tipo_texto = "ULTRA PREMIUM"
				icono = "💎"
			elif roi_tp >= 10 and score >= 55:
				tipo_texto = "PREMIUM"
				icono = "✨"
			elif roi_tp >= 1 and score >= 40:
				tipo_texto = "BÁSICA"
				icono = "🔹"
			else:
				tipo_texto = "DESCARTADA"
				icono = "⛔"

			señal["clasificacion"] = tipo_texto
			señal["icono"] = icono

			# --- Filtro por score mínimo externo (no ejecuta, pero simula) ---
			if score < score_minimo_externo:
				try:
					if isinstance(df.index, pd.DatetimeIndex):
						open_time_ms = int(df.index[-2].timestamp() * 1000)
					elif "open_time" in df.columns:
						open_time_ms = int(df["open_time"].iloc[-2])
					else:
						open_time_ms = 0

					if precio_entrada and tp and sl:
						guardar_simulacion_senal(
							par=par,
							symbol_binance=symbol_binance,
							timeframe="15m",
							open_time_ms=open_time_ms,
							tipo=tipo,
							grupo=grupo_par,
							entry_price=float(precio_entrada),
							tp_price=float(tp),
							sl_price=float(sl),
							max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
							executed=0,
							score=float(score),
							roi_tp=float(roi_tp),
							roi_sl=float(roi_sl) if roi_sl is not None else None,
							adx=float(adx_actual),
							atr=float(atr),
							ml_prob=float(prob_ml) if prob_ml is not None else None,
							etapa_descarto="score_filter",
							motivo_descarto=(
								f"Score {score:.2f} < score_minimo_externo {score_minimo_externo:.2f}"
							),
							indicadores=indicadores_extra,
						)
				except Exception as e:
					print(f"⚠️ No se pudo registrar simulación para score_filter en {par} ({tipo}): {e}")

				guardar_log_descartes(
					par,
					float(roi_tp),
					float(score),
					float(adx_actual),
					float(atr),
					f"Score bajo para {tipo}",
					tipo=tipo,
					grupo=grupo_par,
					etapa="score_filter",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"score_minimo_externo_cfg": float(score_minimo_externo),
						"precio_entrada": float(precio_entrada),
						"tp": float(tp),
						"sl": float(sl),
						"roi_sl": float(roi_sl) if roi_sl is not None else None,
						"spread_ratio": float(spread_ratio),
					},
				)
				continue

			# --- Filtro mercado estancado ---
			if es_mercado_estancado(df, tipo):
				try:
					row = df.iloc[-2]
					close_val = float(row.get("close", close))
					atr_val = float(row.get("ATR", atr))
					adx_val = float(row.get("ADX", adx_actual))
					rango_pct = (atr_val / close_val) if close_val > 0 else None
					vol_val = float(row.get("volume", volumen_actual))
				except Exception:
					close_val = close
					atr_val = atr
					adx_val = adx_actual
					rango_pct = None
					vol_val = volumen_actual

				try:
					if isinstance(df.index, pd.DatetimeIndex):
						open_time_ms = int(df.index[-2].timestamp() * 1000)
					elif "open_time" in df.columns:
						open_time_ms = int(df["open_time"].iloc[-2])
					else:
						open_time_ms = 0

					if precio_entrada and tp and sl:
						guardar_simulacion_senal(
							par=par,
							symbol_binance=symbol_binance,
							timeframe="15m",
							open_time_ms=open_time_ms,
							tipo=tipo,
							grupo=grupo_par,
							entry_price=float(precio_entrada),
							tp_price=float(tp),
							sl_price=float(sl),
							max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
							executed=0,
							score=float(score),
							roi_tp=float(roi_tp),
							roi_sl=float(roi_sl) if roi_sl is not None else None,
							adx=float(adx_val),
							atr=float(atr_val),
							ml_prob=float(prob_ml) if prob_ml is not None else None,
							etapa_descarto="estancamiento",
							motivo_descarto="es_mercado_estancado=True",
							indicadores=indicadores_extra,
						)
				except Exception as e:
					print(f"⚠️ No se pudo registrar simulación para estancamiento en {par} ({tipo}): {e}")

				guardar_log_descartes(
					par,
					float(roi_tp),
					float(score),
					adx_val,
					atr_val,
					"Estancamiento detectado",
					tipo=tipo,
					grupo=grupo_par,
					etapa="estancamiento",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"precio_cierre": close_val,
						"atr_relativo": float(rango_pct) if rango_pct is not None else None,
						"volume": vol_val,
						"spread_ratio": float(spread_ratio),
					},
				)
				continue

			# --- Filtro ROI mínimo global ---
			if roi_tp < PARAMETROS['roi_minimo']:
				try:
					if isinstance(df.index, pd.DatetimeIndex):
						open_time_ms = int(df.index[-2].timestamp() * 1000)
					elif "open_time" in df.columns:
						open_time_ms = int(df["open_time"].iloc[-2])
					else:
						open_time_ms = 0

					if precio_entrada and tp and sl:
						guardar_simulacion_senal(
							par=par,
							symbol_binance=symbol_binance,
							timeframe="15m",
							open_time_ms=open_time_ms,
							tipo=tipo,
							grupo=grupo_par,
							entry_price=float(precio_entrada),
							tp_price=float(tp),
							sl_price=float(sl),
							max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
							executed=0,
							score=float(score),
							roi_tp=float(roi_tp),
							roi_sl=float(roi_sl) if roi_sl is not None else None,
							adx=float(adx_actual),
							atr=float(atr),
							ml_prob=float(prob_ml) if prob_ml is not None else None,
							etapa_descarto="roi_filter",
							motivo_descarto=f"ROI {roi_tp:.2f}% < ROI mínimo {PARAMETROS['roi_minimo']}",
							indicadores=indicadores_extra,
						)
				except Exception as e:
					print(f"⚠️ No se pudo registrar simulación para ROI bajo en {par} ({tipo}): {e}")

				guardar_log_descartes(
					par,
					float(roi_tp),
					float(score),
					float(adx_actual),
					float(atr),
					f"ROI bajo {roi_tp:.2f}%",
					tipo=tipo,
					grupo=grupo_par,
					etapa="roi_filter",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"roi_minimo_cfg": float(PARAMETROS['roi_minimo']),
						"roi_sl": float(roi_sl) if roi_sl is not None else None,
						"precio_entrada": float(precio_entrada),
						"tp": float(tp),
						"sl": float(sl),
						"spread_ratio": float(spread_ratio),
					},
				)
				continue

			# --- Filtro lateralidad suave (ADX bajo + spread aceptable) ---
			if adx_actual < 20 and spread_ratio < PARAMETROS['spread_maximo']:
				try:
					if isinstance(df.index, pd.DatetimeIndex):
						open_time_ms = int(df.index[-2].timestamp() * 1000)
					elif "open_time" in df.columns:
						open_time_ms = int(df["open_time"].iloc[-2])
					else:
						open_time_ms = 0

					if precio_entrada and tp and sl:
						guardar_simulacion_senal(
							par=par,
							symbol_binance=symbol_binance,
							timeframe="15m",
							open_time_ms=open_time_ms,
							tipo=tipo,
							grupo=grupo_par,
							entry_price=float(precio_entrada),
							tp_price=float(tp),
							sl_price=float(sl),
							max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
							executed=0,
							score=float(score),
							roi_tp=float(roi_tp),
							roi_sl=float(roi_sl) if roi_sl is not None else None,
							adx=float(adx_actual),
							atr=float(atr),
							ml_prob=float(prob_ml) if prob_ml is not None else None,
							etapa_descarto="lateralidad",
							motivo_descarto=(
								f"ADX {adx_actual:.2f} < 20 y spread {spread_ratio:.4f} < "
								f"spread_maximo {PARAMETROS['spread_maximo']}"
							),
							indicadores=indicadores_extra,
						)
				except Exception as e:
					print(f"⚠️ No se pudo registrar simulación para lateralidad en {par} ({tipo}): {e}")

				guardar_log_descartes(
					par,
					float(roi_tp),
					float(score),
					float(adx_actual),
					float(atr),
					"Mercado lateral pese a spread aceptable",
					tipo=tipo,
					grupo=grupo_par,
					etapa="lateralidad",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"adx_umbral_lateral": 20.0,
						"adx_actual": float(adx_actual),
						"spread_ratio": float(spread_ratio),
						"spread_maximo_cfg": float(PARAMETROS['spread_maximo']),
						"precio_entrada": float(precio_entrada),
						"tp": float(tp),
						"sl": float(sl),
					},
				)
				continue

			# --- Confirmación multiframe dinámica final ---
			if not confirmar_multitimeframe_dinamico(symbol_binance, tipo):
				try:
					if isinstance(df.index, pd.DatetimeIndex):
						open_time_ms = int(df.index[-2].timestamp() * 1000)
					elif "open_time" in df.columns:
						open_time_ms = int(df["open_time"].iloc[-2])
					else:
						open_time_ms = 0

					if precio_entrada and tp and sl:
						guardar_simulacion_senal(
							par=par,
							symbol_binance=symbol_binance,
							timeframe="15m",
							open_time_ms=open_time_ms,
							tipo=tipo,
							grupo=grupo_par,
							entry_price=float(precio_entrada),
							tp_price=float(tp),
							sl_price=float(sl),
							max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
							executed=0,
							score=float(score),
							roi_tp=float(roi_tp),
							roi_sl=float(roi_sl) if roi_sl is not None else None,
							adx=float(adx_actual),
							atr=float(atr),
							ml_prob=float(prob_ml) if prob_ml is not None else None,
							etapa_descarto="multiframe_confirm",
							motivo_descarto="confirmar_multitimeframe_dinamico=False",
							indicadores=indicadores_extra,
						)
				except Exception as e:
					print(f"⚠️ No se pudo registrar simulación para multiframe en {par} ({tipo}): {e}")

				guardar_log_descartes(
					par,
					float(roi_tp),
					float(score),
					float(adx_actual),
					float(atr),
					"Multiframe no confirmado",
					tipo=tipo,
					grupo=grupo_par,
					etapa="multiframe_confirm",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"multiframe_confirmado": False,
						"precio_entrada": float(precio_entrada),
						"tp": float(tp),
						"sl": float(sl),
						"spread_ratio": float(spread_ratio),
					},
				)
				continue

			# --- Filtro monto mínimo + ROI ---
			if MODO_EJECUCION != "sim":
				if monto_usdt < 6 and roi_tp < 0.3:
					print(f"⛔ Señal descartada por monto mínimo: {par} | ROI: {roi_tp:.2f}% | Monto: {monto_usdt}")
					try:
						if isinstance(df.index, pd.DatetimeIndex):
							open_time_ms = int(df.index[-2].timestamp() * 1000)
						elif "open_time" in df.columns:
							open_time_ms = int(df["open_time"].iloc[-2])
						else:
							open_time_ms = 0

						if precio_entrada and tp and sl:
							guardar_simulacion_senal(
								par=par,
								symbol_binance=symbol_binance,
								timeframe="15m",
								open_time_ms=open_time_ms,
								tipo=tipo,
								grupo=grupo_par,
								entry_price=float(precio_entrada),
								tp_price=float(tp),
								sl_price=float(sl),
								max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
								executed=0,
								score=float(score),
								roi_tp=float(roi_tp),
								roi_sl=float(roi_sl) if roi_sl is not None else None,
								adx=float(adx_actual),
								atr=float(atr),
								ml_prob=float(prob_ml) if prob_ml is not None else None,
								etapa_descarto="monto_roi_filter",
								motivo_descarto=(
									f"monto_usdt {monto_usdt:.2f} < 6 y ROI {roi_tp:.2f}% < 0.3%"
								),
								indicadores=indicadores_extra,
							)
					except Exception as e:
						print(f"⚠️ No se pudo registrar simulación para monto+ROI en {par} ({tipo}): {e}")

					guardar_log_descartes(
						par,
						float(roi_tp),
						float(score),
						float(adx_actual),
						float(atr),
						"Monto < 6 USDT y ROI < 0.3%",
						tipo=tipo,
						grupo=grupo_par,
						etapa="monto_roi_filter",
						ml_prob=float(prob_ml) if prob_ml is not None else None,
						extra={
							"monto_usdt": float(monto_usdt),
							"monto_minimo_cfg": 6.0,
							"roi_tp": float(roi_tp),
							"roi_tp_umbral_local": 0.3,
							"roi_minimo_cfg": float(PARAMETROS.get("roi_minimo", 0.0)),
							"roi_sl": float(roi_sl) if roi_sl is not None else None,
							"precio_entrada": float(precio_entrada),
							"tp": float(tp),
							"sl": float(sl),
							"spread_ratio": float(spread_ratio),
						},
					)
					continue

				# --- Ajuste mínimo de monto ---
				elif monto_usdt < 6.1:
					print(f"🔁 Monto ajustado de {monto_usdt:.2f} a 6.1 USDT para {par}")

			print(f"\n📌 Señal generada para {par} ({tipo})")
			print(f"  ➤ ROI TP: {roi_tp:.2f}% | ROI SL: {roi_sl:.2f}%")
			print(f"  ➤ Score: {score} | ADX: {adx_actual:.2f} | ATR: {atr:.4f}")
			print(f"  ➤ Entrada: {precio_entrada} | Spread: {spread_ratio:.2f}%")
			print("-" * 50)

			print(f"✅ Fin del análisis para {par}.\n" + "=" * 60 + "\n")

			# --- Último filtro: ADX bajo + score bajo ---
			if adx_actual < 20 and score < PARAMETROS["score_minimo"]:
				print(f"📉 {par} en mercado lateral (ADX {adx_actual:.2f}) y score bajo ({score}). Señal descartada.")
				try:
					if isinstance(df.index, pd.DatetimeIndex):
						open_time_ms = int(df.index[-2].timestamp() * 1000)
					elif "open_time" in df.columns:
						open_time_ms = int(df["open_time"].iloc[-2])
					else:
						open_time_ms = 0

					if precio_entrada and tp and sl:
						guardar_simulacion_senal(
							par=par,
							symbol_binance=symbol_binance,
							timeframe="15m",
							open_time_ms=open_time_ms,
							tipo=tipo,
							grupo=grupo_par,
							entry_price=float(precio_entrada),
							tp_price=float(tp),
							sl_price=float(sl),
							max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
							executed=0,
							score=float(score),
							roi_tp=float(roi_tp),
							roi_sl=float(roi_sl) if roi_sl is not None else None,
							adx=float(adx_actual),
							atr=float(atr),
							ml_prob=float(prob_ml) if prob_ml is not None else None,
							etapa_descarto="lateral_score",
							motivo_descarto=(
								f"ADX {adx_actual:.2f} < 20 y score {score:.2f} < "
								f"score_minimo {PARAMETROS['score_minimo']}"
							),
							indicadores=indicadores_extra,
						)
				except Exception as e:
					print(f"⚠️ No se pudo registrar simulación para lateral_score en {par} ({tipo}): {e}")

				guardar_log_descartes(
					par,
					float(roi_tp),
					float(score),
					float(adx_actual),
					float(atr),
					"Mercado lateral con score bajo",
					tipo=tipo,
					grupo=grupo_par,
					etapa="lateral_score",
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					extra={
						"adx_umbral_lateral": 20.0,
						"adx_actual": float(adx_actual),
						"score_minimo_cfg": float(PARAMETROS["score_minimo"]),
						"score": float(score),
					},
				)
				continue

			# --- Registrar simulación ejecutada ---
			try:
				if isinstance(df.index, pd.DatetimeIndex):
					open_time_ms = int(df.index[-2].timestamp() * 1000)
				elif "open_time" in df.columns:
					open_time_ms = int(df["open_time"].iloc[-2])
				else:
					open_time_ms = 0

				guardar_simulacion_senal(
					par=par,
					symbol_binance=symbol_binance,
					timeframe="15m",
					open_time_ms=open_time_ms,
					tipo=tipo,
					grupo=grupo_par,
					entry_price=float(precio_entrada),
					tp_price=float(tp),
					sl_price=float(sl),
					max_hold_bars=int(PARAMETROS.get("max_hold_bars_sim", 96)),
					executed=1,
					score=float(score),
					roi_tp=float(roi_tp),
					roi_sl=float(roi_sl) if roi_sl is not None else None,
					adx=float(adx_actual),
					atr=float(atr),
					ml_prob=float(prob_ml) if prob_ml is not None else None,
					etapa_descarto=None,
					motivo_descarto=None,
					indicadores=indicadores_extra,
				)
			except Exception as e:
				print(f"⚠️ No se pudo registrar simulación para señal válida en {par} ({tipo}): {e}")

			# --- Log de ejecución ---
			guardar_log_ejecucion(
				par,
				float(score),
				float(roi_tp),
				float(adx_actual),
				"Señal válida",
				tipo=tipo,
				grupo=grupo_par,
				ml_prob=float(prob_ml) if prob_ml is not None else None,
				etapa="ejecucion",
				atr=float(atr),
				roi_sl=float(roi_sl) if roi_sl is not None else None,
				monto_usdt=float(monto_usdt),
				entrada=float(precio_entrada),
				tp=float(tp),
				sl=float(sl),
				spread_ratio=float(spread_ratio),
			)

			# --- Actualizar mejor_señal ---
			if not mejor_señal:
				mejor_señal = [señal]
			else:
				s1 = mejor_señal[0]
				s2 = señal
				if s2["score"] > s1["score"]:
					mejor_señal = [s2]
				elif s2["score"] == s1["score"] and s2["roi_tp"] > s1["roi_tp"]:
					mejor_señal = [s2]
				elif s2["score"] == s1["score"] and s2["roi_tp"] == s1["roi_tp"]:
					if s2["prioridad"] > s1["prioridad"]:
						mejor_señal = [s2]

		# ==========================================================
		# CIERRE FUNCIÓN
		# ==========================================================
		if mejor_señal:
			return mejor_señal, None
		else:
			guardar_log_descartes(
				par,
				0.0,  # roi_tp
				0.0,  # score
				adx_actual if adx_actual is not None else 0.0,
				atr if atr is not None else 0.0,
				"Sin señales válidas tras análisis técnico",
				tipo=None,
				grupo=grupo_par,
				etapa="post_analisis",
				ml_prob=float(prob_ml) if prob_ml is not None else None,
				extra={},
			)
			return [], "sin_senales_validas"

	except Exception as e:
		error_msg = str(e)
		tb = traceback.format_exc()
		print(f"❌ Error en analizar_par para {par}: {error_msg}")

		guardar_log_descartes(
			par,
			0.0,
			0.0,
			0.0,
			0.0,
			"Error en analizar_par",
			tipo=None,
			grupo=grupo_par,
			etapa="error",
			ml_prob=None,
			extra={
				"error_msg": error_msg,
				"traceback": tb,
			},
		)
		return [], f"error_{par}"


def analizar_par_wrapper(args, contadores_descartes):
	par, volumen_minimo_24h, score_minimo_externo, saldo_falso_usdt, grupo_cfg = args
	symbol_binance = par
	try:
		señales, motivo = analizar_par(par, volumen_minimo_24h, score_minimo_externo, saldo_falso_usdt, grupo_cfg=grupo_cfg)
		if not señales and motivo:
			contadores_descartes[motivo] = contadores_descartes.get(motivo, 0) + 1
		return señales

	except Exception as e:
		print(f"❌ Error al analizar {symbol_binance}: {e}")
		return []

def ajustar_estrategia_mercado(df=None):
	try:
		if df is None:
			df = exchange.fetch_ohlcv("BTC/USDT", timeframe="15m", limit=200)
			df = pd.DataFrame(df, columns=["timestamp","open","high","low","close","volume"])
			df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

		df['ATR'] = df['high'] - df['low']
		df['close'] = df['close'].astype(float)
		df['ATR%'] = df['ATR'] / df['close']
		df.dropna(inplace=True)
		df['ADX'] = ta_adx(df, 14)

		adx = df['ADX'].iloc[-2]
		atrp = df['ATR%'].iloc[-2]

		print(f"📈 Mercado: ADX={adx:.2f}, ATR%={atrp:.4f}")

		if not PARAMETROS.get("usar_score_dinamico", True):
			print("🔒 Score mínimo fijo en config.py. No se modifica.")
			return

		# Ajuste según ADX y ATR%
		if adx >= 30:
			# 📌 Fuerte Tendencia: Perfil Agresivo
			PARAMETROS_DINAMICOS_ACTUALES.update({
				'score_minimo': PARAMETROS["score_alto"],
				'volumen_minimo_24h': PARAMETROS["volumen_estricto"],
				'volumen_ratio_minimo': 0.75,
				'spread_maximo': PARAMETROS["spread_bajo"],
				'roi_minimo': PARAMETROS["roi_alto"],
				'tipo_orden_preferido': 'MARKET',
				'regimen_mercado': 'tendencial'
			})
			print("🚀 Estrategia: Tendencia FUERTE. Perfil RIESGO ALTO. Priorizando MARKET y ROI Alto.")
		elif adx >= 20 and atrp >= PARAMETROS["atr_dinamico_por_adx"]["medio"]:
			# 📌 Tendencia Débil: Perfil Conservador
			PARAMETROS_DINAMICOS_ACTUALES.update({
				'score_minimo': PARAMETROS["score_medio"],
				'volumen_minimo_24h': 500000,
				'volumen_ratio_minimo': 0.6,
				'spread_maximo': 0.20,
				'roi_minimo': PARAMETROS["roi_minimo"],
				'tipo_orden_preferido': 'MIXTO',
				'regimen_mercado': 'transicional'
			})
			print("📊 Estrategia: Tendencia DÉBIL. Perfil RIESGO MODERADO. Combinando LIMIT y MARKET.")
		else:
			# 📌 Mercado Lateral: Scalp o Rango Corto
			PARAMETROS_DINAMICOS_ACTUALES.update({
				'score_minimo': PARAMETROS["score_minimo"],
				'volumen_minimo_24h': 300000,
				'volumen_ratio_minimo': 0.4,
				'spread_maximo': 0.30,
				'roi_minimo': PARAMETROS["roi_bajo"],
				'tipo_orden_preferido': 'LIMIT',
				'regimen_mercado': 'lateral'
			})
			print("⚠️ Estrategia: Mercado LATERAL. Perfil RIESGO BAJO. Priorizando LIMIT y ROI Bajo.")

		# ✅ Log del perfil activo
		print(f"📋 Perfil Activo: Score Mínimo={PARAMETROS_DINAMICOS_ACTUALES.get('score_minimo', PARAMETROS['score_minimo'])}, ROI Mínimo={PARAMETROS_DINAMICOS_ACTUALES.get('roi_minimo', PARAMETROS['roi_minimo'])}%, Volumen Mínimo={PARAMETROS_DINAMICOS_ACTUALES.get('volumen_minimo_24h', PARAMETROS['volumen_minimo_24h'])}, Spread Máximo={PARAMETROS_DINAMICOS_ACTUALES.get('spread_maximo', PARAMETROS['spread_maximo'])*100:.1f}%, Tipo de Orden Preferido={PARAMETROS_DINAMICOS_ACTUALES.get('tipo_orden_preferido', PARAMETROS.get('tipo_orden_preferido', 'LIMIT'))}")
	except Exception as e:
		print(f"⚠️ Error ajustando estrategia de mercado: {e}")
