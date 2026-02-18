# Indicadores Module
import datetime
import pandas as pd
import pandas_ta as ta
from binance_client import exchange
from config import PARAMETROS, PARES, SCORE_WEIGHTS, MATRIZ_SCORE
from data_manager import obtener_ohlcv
from utils import round_to_tick

def obtener_tick_size(exchange, symbol):
	"""
	Devuelve tick size real del exchange para el símbolo.
	Robusto: si llega symbol spot (BTC/USDT) y el market es futures (BTC/USDT:USDT),
	intenta resolverlo.
	"""
	# Asegurar markets cargados
	if not getattr(exchange, "markets", None):
		exchange.load_markets()

	sym = symbol

	# Si el símbolo no existe pero existe en formato futures ":USDT", úsalo.
	if sym not in exchange.markets and (sym + ":USDT") in exchange.markets:
		sym = sym + ":USDT"

	# Si viene ya con ":USDT" y no existe, intentar fallback a spot (raro, pero por las dudas)
	if sym not in exchange.markets and sym.endswith(":USDT"):
		spot = sym.replace(":USDT", "")
		if spot in exchange.markets:
			sym = spot

	market = exchange.market(sym)

	# PRIORIDAD 1: Binance filters (tickSize real)
	filters = market.get("info", {}).get("filters", [])
	for f in filters:
		if f.get("filterType") == "PRICE_FILTER" and "tickSize" in f:
			try:
				return float(f["tickSize"])
			except:
				pass

	# PRIORIDAD 2: precision.price (número de decimales) => tick = 10^-precision
	prec = market.get("precision", {}).get("price", None)
	if isinstance(prec, int) and prec >= 0:
		return 10 ** (-prec)

	return None

def obtener_score_matriz(clave_categoria, clave_validacion, tipo_señal):
	"""
	Devuelve el score de la MATRIZ_SCORE según categoría, validación y tipo_señal de señal (LONG o SHORT).
	Si no existe, devuelve 0.
	"""
	try:
		return MATRIZ_SCORE[clave_categoria][clave_validacion].get(tipo_señal, 0)
	except:
		return 0
	
def calcular_rr_dinamico(score, adx, roi_tp, tipo_señal, ema20, ema50):
	rr = 1.0  # base neutral conservadora

	# Score técnico (reescalado al rango 30-40)
	if score >= 38:
		rr += 0.4
	elif score >= 35:
		rr += 0.2
	elif score < 33:
		rr -= 0.2

	# ADX (fuerza de tendencia)
	if adx >= 30:
		rr += 0.3
	elif adx < 20:
		rr -= 0.2

	# Estructura de EMAs
	if tipo_señal == "LONG" and ema20 > ema50:
		rr += 0.2
	elif tipo_señal == "SHORT" and ema20 < ema50:
		rr += 0.2
	else:
		rr -= 0.1

	# ROI estimado exagerado con score bajo
	if roi_tp >= 6 and score < 35:
		rr -= 0.3

	# Aplicar límites seguros
	rr = max(1.0, min(rr, 2.0))  # mínimo 1.0, máximo 2.0

	return round(rr, 2)

def validar_sl_tp(entrada, sl, tp, tipo_señal, apalancamiento, roi_cap_pct=20, tol_rr=0.02, tol_roi=0.05):
	assert entrada > 0 and sl > 0 and tp > 0
	if tipo_señal == "LONG":
		assert sl < entrada < tp
	elif tipo_señal == "SHORT":
		assert tp < entrada < sl
	else:
		raise ValueError("tipo_señal inválido")

	dist_riesgo = abs(entrada - sl)
	dist_gan = abs(tp - entrada)
	rr = dist_gan / dist_riesgo if dist_riesgo else float("inf")
	assert rr > 0, "RR inválido"

	# ROI teórico y cap por leverage
	roi_tp = (dist_gan / entrada) * apalancamiento * 100
	assert roi_tp <= roi_cap_pct + 1e-9, f"ROI_TP {roi_tp:.2f}% excede cap {roi_cap_pct}%"
	return rr, roi_tp

def ta_rsi(series, period=14):
	delta = series.diff()
	gain = delta.where(delta > 0, 0)
	loss = -delta.where(delta < 0, 0)
	avg_gain = gain.rolling(window=period).mean()
	avg_loss = loss.rolling(window=period).mean()
	rs = avg_gain / avg_loss
	rsi = 100 - (100 / (1 + rs))
	return rsi

def ta_adx(df, period=14):
	up_move   = df['high'].diff()
	down_move = -df['low'].diff()

	plus_dm  = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
	minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

	tr = pd.concat([
		df['high'] - df['low'],
		(df['high'] - df['close'].shift()).abs(),
		(df['low']  - df['close'].shift()).abs()
	], axis=1).max(axis=1).replace(0, 1e-10)

	tr_smoothed = tr.ewm(alpha=1/period, adjust=False).mean()
	plus_di  = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / tr_smoothed)
	minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / tr_smoothed)

	denom = (plus_di + minus_di).replace(0, 1e-10)
	dx = ((plus_di - minus_di).abs() / denom) * 100
	adx = dx.ewm(alpha=1/period, adjust=False).mean().clip(lower=0, upper=100)
	return adx

def bollinger_bands(series, n=20, k=2):
	sma = series.rolling(n).mean()
	std = series.rolling(n).std()
	upper = sma + k * std
	lower = sma - k * std
	return sma, upper, lower

def agregar_indicadores(df):
	"""
	Aplica todos los indicadores técnicos necesarios al DataFrame.
	Devuelve el mismo DataFrame con las columnas adicionales.
	"""
	
	# EMA
	df['EMA_9'] = df['close'].ewm(span=9).mean()
	df['EMA_21'] = df['close'].ewm(span=21).mean()
	df['EMA_20'] = df['close'].ewm(span=20).mean()
	df['EMA_50'] = df['close'].ewm(span=50).mean()
	df["EMA_100"] = df["close"].ewm(span=100, adjust=False).mean()
	df["EMA_200"] = df["close"].ewm(span=200, adjust=False).mean()

	# RSI
	df['RSI'] = ta_rsi(df['close'], 14)

	# MACD
	exp1 = df['close'].ewm(span=12, adjust=False).mean()
	exp2 = df['close'].ewm(span=26, adjust=False).mean()
	df['MACD'] = exp1 - exp2
	df['MACD_signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
	df['MACD_hist'] = df['MACD'] - df['MACD_signal']

	# ADX
	df['ADX'] = ta_adx(df, 14)

	# ATR
	df['ATR'] = ta.atr(high=df['high'], low=df['low'], close=df['close'], length=14)

	# Bollinger
	df['BB_middle'], df['BB_upper'], df['BB_lower'] = bollinger_bands(df['close'])
 
	# RSI
	df["RSI14"]  = df["RSI"]
	df["ATR14"]  = df["ATR"]
	df["ADX14"]  = df["ADX"]
 
	df["BB_MID20"]   = df["BB_middle"]
	df["BB_UPPER20"] = df["BB_upper"]
	df["BB_LOWER20"] = df["BB_lower"]
	denom_bb = df["BB_MID20"].replace(0, 1e-12)
	df["BB_WIDTH20"] = (df["BB_UPPER20"] - df["BB_LOWER20"]) / denom_bb
	
	# Volume
	df["VOLUME_SMA20"] = df["volume"].rolling(20).mean()
	denom_vol = df["VOLUME_SMA20"].replace(0, 1e-12)
	df["VOLUME_REL"]   = df["volume"] / denom_vol
	
	# Geometría de vela
	df["BODY"]       = df["close"] - df["open"]
	max_oc = pd.concat([df["open"], df["close"]], axis=1).max(axis=1)
	min_oc = pd.concat([df["open"], df["close"]], axis=1).min(axis=1)
	df["UPPER_WICK"] = (df["high"] - max_oc).clip(lower=0.0)
	df["LOWER_WICK"] = (min_oc - df["low"]).clip(lower=0.0)

	# Retornos y pendiente EMA20
	df["RET_1"] = df["close"].pct_change(1)
	df["RET_4"] = df["close"].pct_change(4)
	df["EMA20_SLOPE"] = df["EMA_20"].diff()
 
	# Señal temprana
	df["early_signal_score"] = calcular_early_signal_score(df)

	return df

def cargar_datos_multiframe(par, timeframes=["1h", "4h"]):
	datos = {}
	for tf in timeframes:
		try:
			df_raw = obtener_ohlcv(exchange, par, timeframe=tf)
			df = pd.DataFrame(df_raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
			df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
			df.set_index('timestamp', inplace=True)
			df = agregar_indicadores(df)
			df.dropna(inplace=True)
			datos[tf] = df
		except Exception as e:
			print(f"❌ Error al cargar {tf} para {par}: {e}")
			datos[tf] = None
	return datos

def resample_ohlc(df15, rule):
	if not isinstance(df15.index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
		if "timestamp" in df15.columns:
			df15 = df15.set_index(pd.to_datetime(df15["timestamp"]))
		else:
			raise ValueError("DataFrame sin índice temporal ni columna 'timestamp'")
	df = df15.resample(rule).agg({
		"open":"first","high":"max","low":"min","close":"last","volume":"sum"
	}).dropna()
	return agregar_indicadores(df)

def calcular_tp_por_riesgo_ajustado(entrada, sl, tipo_señal, ratio, roi_maximo_pct=20, apalancamiento=1, tick_size=None):
	if entrada <= 0 or sl <= 0:
		return None

	dist = abs(entrada - sl)
	cap_precio_pct = (roi_maximo_pct / max(1, apalancamiento)) / 100.0

	if tipo_señal == "LONG":
		tp_raw = min(entrada + dist * ratio, entrada * (1 + cap_precio_pct))
		return round_to_tick(tp_raw, tick_size, mode="down") if tick_size else round(tp_raw, 6)

	if tipo_señal == "SHORT":
		tp_raw = max(entrada - dist * ratio, entrada * (1 - cap_precio_pct))
		return round_to_tick(tp_raw, tick_size, mode="up") if tick_size else round(tp_raw, 6)

	raise ValueError(f"Tipo inválido: {tipo_señal}")

def calcular_sl_por_riesgo_3a1(entrada, tp, tipo_señal):
	"""
	Retorna un SL que garantice una relación riesgo-beneficio 3:1.
	"""
	beneficio = abs(tp - entrada)
	if beneficio == 0:
		return None
	riesgo = beneficio / 3
	if tipo_señal == "LONG":
		return round(entrada - riesgo, 6)
	else:
		return round(entrada + riesgo, 6)

def calcular_early_signal_score(df, tipo_señal=None):
	"""
	Calcula una puntuación acumulativa si hay señales tempranas:
	- Cruce de EMAs (20/50)
	- Ruptura de bandas de Bollinger
	- Volumen alto comparado con el promedio
	- Vela impulsiva con volumen fuerte
	- RSI en contexto favorable
	- Aceleración de volumen
	"""
	score = 0

	# Verificaciones mínimas
	if df.shape[0] < 50 or any(col not in df.columns for col in ['EMA_20', 'EMA_50', 'BB_upper', 'BB_lower', 'RSI', 'close', 'open', 'high', 'low', 'volume']):
		return 0

	# Cruce de EMAs
	cruce_alcista = df['EMA_20'].iloc[-3] < df['EMA_50'].iloc[-3] and df['EMA_20'].iloc[-2] > df['EMA_50'].iloc[-2]
	cruce_bajista = df['EMA_20'].iloc[-3] > df['EMA_50'].iloc[-3] and df['EMA_20'].iloc[-2] < df['EMA_50'].iloc[-2]

	# Ruptura de Bandas de Bollinger
	cierre = df['close'].iloc[-2]
	ruptura_bollinger = cierre > df['BB_upper'].iloc[-2] or cierre < df['BB_lower'].iloc[-2]

	# Volumen
	volumen_actual = df['volume'].iloc[-2]
	volumen_promedio = df['volume'].rolling(20).mean().iloc[-2]
	volumen_ratio = volumen_actual / volumen_promedio if volumen_promedio else 0

	if volumen_ratio < 0.5:
		return 0  # volumen demasiado bajo

	if volumen_ratio > 2:
		score += 5
	elif volumen_ratio > 1.5:
		score += 3
	elif volumen_ratio > 1.2:
		score += 1

	# Aceleración de volumen (máximo reciente)
	if volumen_actual >= df['volume'].rolling(10).max().iloc[-2]:
		score += 2

	# Vela impulsiva
	cuerpo = abs(df['close'].iloc[-2] - df['open'].iloc[-2])
	vela_total = df['high'].iloc[-2] - df['low'].iloc[-2]
	vela_total = vela_total if vela_total != 0 else 1e-6
	cuerpo_pct = cuerpo / vela_total

	if cuerpo_pct > 0.6 and volumen_ratio > 1.5:
		score += 4

	# Confirmaciones técnicas
	if cruce_alcista or cruce_bajista:
		score += 4
	if ruptura_bollinger:
		score += 3

	# Bonificación combinada por tipo_señal
	if tipo_señal == "LONG" and cruce_alcista and cierre > df['BB_upper'].iloc[-2]:
		score += 2
	elif tipo_señal == "SHORT" and cruce_bajista and cierre < df['BB_lower'].iloc[-2]:
		score += 2

	# RSI favorable
	rsi = df['RSI'].iloc[-2]
	if tipo_señal == "LONG" and cruce_alcista and rsi < 50:
		score += 1
	elif tipo_señal == "SHORT" and cruce_bajista and rsi > 50:
		score += 1

	# Limitar el score máximo (opcional)
	score = min(score, 20)

	return score

def detectar_estancamiento(df, tipo_señal, precio_entrada, tiempo_abierto_minutos):
	"""
	Estancamiento avanzado: sin avance en X tiempo, baja volatilidad y sin señales de continuación.
	"""
	try:
		if df is None or len(df) < 30:
			return False

		close_actual = df["close"].iloc[-2]
		max_close = df["close"].iloc[-15:].max()  # últimos ~4h si 15m timeframe
		min_close = df["close"].iloc[-15:].min()
		atr = df["ATR"].iloc[-2]
		atr_pct = atr / close_actual
		adx = df["ADX"].iloc[-2]
		rsi = df["RSI"].iloc[-2]
		ema20 = df["EMA_20"].iloc[-2]
		ema50 = df["EMA_50"].iloc[-2]
		
		sin_avance = False
		caida_sostenida = False

		if tipo_señal == "LONG":
			sin_avance = max_close <= precio_entrada * 1.01
			caida_sostenida = min_close < precio_entrada * 0.99
		else:
			sin_avance = min_close >= precio_entrada * 0.99
			caida_sostenida = max_close > precio_entrada * 1.01

		# Condiciones técnicas de lateralización
		condiciones_laterales = [
			atr_pct < 0.005,
			abs(ema20 - ema50) / close_actual < 0.002,
			adx < 15,
			45 < rsi < 55
		]

		estancado = (
			tiempo_abierto_minutos > 30 and
			(sin_avance or caida_sostenida) and
			sum(condiciones_laterales) >= 2
		)

		return estancado

	except Exception as e:
		print(f"⚠️ Error en detectar_estancamiento: {e}")
		return False

def subida_vertical_sin_consolidacion(df, umbral_velas=4, umbral_rango=1.5):
	"""
	Detecta una subida vertical compuesta por varias velas verdes fuertes sin consolidación.
	"""
	try:
		if df is None or len(df) < umbral_velas + 1:
			return False

		ultimas_velas = df[-umbral_velas:]

		velas_verdes = 0
		cuerpos_fuertes = 0
		total_rango = 0

		for _, row in ultimas_velas.iterrows():
			cuerpo = abs(row["close"] - row["open"])
			rango = row["high"] - row["low"]

			if row["close"] > row["open"]:
				velas_verdes += 1
			if cuerpo > (rango * 0.6):
				cuerpos_fuertes += 1
			total_rango += rango

		rango_total_medio = total_rango / umbral_velas
		rango_prev_20 = df["high"].rolling(20).max().iloc[-umbral_velas - 1] - df["low"].rolling(20).min().iloc[-umbral_velas - 1]

		sin_consolidacion = rango_total_medio > (rango_prev_20 / umbral_rango)

		return velas_verdes >= umbral_velas and cuerpos_fuertes >= umbral_velas and sin_consolidacion

	except Exception as e:
		print(f"⚠️ Error en subida_vertical_sin_consolidacion: {e}")
		return False

	
def es_mercado_estancado(df, tipo_señal):
	try:
		if df is None or len(df) < 30:
			return False

		ultimas_velas = df[-20:]

		maximo = ultimas_velas["high"].max()
		minimo = ultimas_velas["low"].min()
		rango = maximo - minimo
		rango_pct = rango / df["close"].iloc[-2]

		adx_prom = ultimas_velas["ADX"].mean()
		atr_prom = ultimas_velas["ATR"].mean()
		close_actual = df["close"].iloc[-2]

		# Estancamiento: rango muy pequeño, adx bajo, atr bajo
		if rango_pct < 0.005 and adx_prom < 15 and atr_prom / close_actual < 0.01:
			return True

		return False
	except Exception as e:
		print(f"⚠️ Error en es_mercado_estancado: {e}")
		return False

def obtener_peso_por_horario():
	hora_actual = datetime.datetime.utcnow().hour  # Binance está en UTC
	if 0 <= hora_actual <= 6:
		return 1.1  # noche (Asia)
	elif 7 <= hora_actual <= 13:
		return 0.9  # apertura Europa
	elif 14 <= hora_actual <= 18:
		return 0.8  # apertura USA (ruido, trampas)
	else:
		return 1.0  # resto

def detectar_rebote_agresivo(df):
	"""
	Evalúa si hay un rebote fuerte con cruce de EMA y cierre de vela contundente.
	Devuelve un puntaje adicional para el score técnico.
	"""
	if len(df) < 2:
		return 0

	ema9 = df['EMA_9'].iloc[-2]
	ema21 = df['EMA_21'].iloc[-2]
	close = df['close'].iloc[-2]
	open_ = df['open'].iloc[-2]
	high = df['high'].iloc[-2]
	low = df['low'].iloc[-2]
	cuerpo = abs(close - open_)
	vela_total = high - low

	score_bonus = 0

	if ema9 > ema21 and close > open_ and close > high - 0.25 * vela_total:
		score_bonus += SCORE_WEIGHTS["rebote_ema_close"]
	if cuerpo > 0.5 * vela_total:
		score_bonus += SCORE_WEIGHTS["rebote_vela_fuerte"]
	if df['volume'].iloc[-2] > df['volume'].rolling(20).mean().iloc[-2] * 1.5:
		score_bonus += SCORE_WEIGHTS["rebote_volumen"]

	return score_bonus

def penalizar_falsa_continuacion(df, tipo_señal):
	score = 0
	rsi = df["RSI"].iloc[-2]
	vol = df["volume"].iloc[-2]
	vol_mean = df["volume"].rolling(20).mean().iloc[-2]
	
	if tipo_señal == "LONG" and rsi > 65 and vol < vol_mean * 1.2:
		score += obtener_score_matriz("momentum", "falsa_continuacion_en_long", "LONG")
	return score

def evaluar_confirmacion_multiframe(df_1h, df_4h, tipo_señal):
	score = 0
	try:
		ema_1h = df_1h['EMA_20'].iloc[-2] - df_1h['EMA_50'].iloc[-2]
		ema_4h = df_4h['EMA_20'].iloc[-2] - df_4h['EMA_50'].iloc[-2]
		if tipo_señal == "LONG" and (ema_1h <= 0 or ema_4h <= 0):
			score += obtener_score_matriz("cruces_y_confirmaciones", "falta_confirmacion_multiframe", "LONG")
		if tipo_señal == "LONG" and ema_1h > 0 and ema_4h > 0:
			score += SCORE_WEIGHTS.get("validacion_multiframe", 5)
		elif tipo_señal == "SHORT" and ema_1h < 0 and ema_4h < 0:
			score += SCORE_WEIGHTS.get("validacion_multiframe", 5)
	except:
		pass
	return score

def detectar_caida_agresiva(df, tipo_señal):
	"""
	Evalúa si hay una caída agresiva reciente para sumar score a señales SHORT.
	Condiciones:
	- Últimas 3 velas rojas con cuerpo dominante
	- Volumen creciente
	- RSI bajando y < 50
	"""
	try:
		score = 0
		ultimas = df[-4:]
		rojas = 0
		volumen_creciente = True

		for i in range(-3, 0):
			open_price = df['open'].iloc[i]
			close_price = df['close'].iloc[i]
			high = df['high'].iloc[i]
			low = df['low'].iloc[i]
			cuerpo = abs(close_price - open_price)
			vela_total = high - low

			if close_price < open_price and cuerpo > 0.5 * vela_total:
				rojas += 1

			if i < -1:
				if df['volume'].iloc[i+1] < df['volume'].iloc[i]:
					volumen_creciente = False

		rsi_actual = df['RSI'].iloc[-2]
		rsi_anterior = df['RSI'].iloc[-3]

		if tipo_señal == "SHORT" and rojas >= 2 and volumen_creciente and rsi_actual < 50 and rsi_actual < rsi_anterior:
			score += obtener_score_matriz("estructura_mercado", "caida_agresiva_con_confirmacion", "SHORT")  # +10 al score si cumple todo
		else:
			return 0
	except Exception as e:
		print(f"⚠️ Error en detectar_caida_agresiva: {e}")
		return score
	return score

def detectar_resistencias(df, lookback=20):
	resistencias = []
	highs = df["high"].tolist()

	for i in range(lookback, len(highs) - lookback):
		ventana = highs[i - lookback:i + lookback + 1]
		if highs[i] == max(ventana):
			resistencias.append(highs[i])

	return sorted(set(resistencias), reverse=True)[:2]

def detectar_soportes(df, lookback=20):
	soportes = []
	lows = df["low"].tolist()

	for i in range(lookback, len(lows) - lookback):
		ventana = lows[i - lookback:i + lookback + 1]
		if lows[i] == min(ventana):
			soportes.append(lows[i])

	return sorted(set(soportes))[:2]

def evaluar_early_signals(df):
	score = 0
	if 'early_signal_score' not in df.columns:
		df["early_signal_score"] = calcular_early_signal_score(df)
	try:
		early_score = df['early_signal_score'].iloc[-2]
		peso = 1.0 if early_score < 5 else 1.5 if early_score < 10 else 2.0
		if early_score > 0:
			score += early_score * peso
	except Exception as e:
		print(f"⚠️ Error en evaluar_early_signals: {e}")
	return score

def evaluar_tendencia(df, tipo_señal):
	score = 0
	if tipo_señal == "LONG":
		if df['EMA_20'].iloc[-2] > df['EMA_50'].iloc[-2]:
			score += obtener_score_matriz("tendencia", "tendencia_alcista_corto_plazo", "LONG")
		if df['MACD'].iloc[-2] > df['MACD_signal'].iloc[-2]:
			score += obtener_score_matriz("tendencia", "impulso_alcista", "LONG")
	elif tipo_señal == "SHORT":
		if df['EMA_20'].iloc[-2] < df['EMA_50'].iloc[-2]:
			score += obtener_score_matriz("tendencia", "tendencia_bajista_corto_plazo", "SHORT")
		if df['MACD'].iloc[-2] < df['MACD_signal'].iloc[-2]:
			score += obtener_score_matriz("tendencia", "impulso_bajista", "SHORT")
	return score

def evaluar_volumen(df, tipo_señal):
	score = 0
	vol_actual = df['volume'].iloc[-2]
	vol_media = df['volume'].rolling(20).mean().iloc[-2]
	if tipo_señal == "LONG":
		if vol_actual > vol_media:
			score += obtener_score_matriz("volumen", "volumen_confirmacion", "LONG")
	elif tipo_señal == "SHORT":
		if vol_actual > vol_media:
			score += obtener_score_matriz("volumen", "volumen_confirmacion", "SHORT")
	return score

def evaluar_rsi(df, tipo_señal):
	score = 0
	rsi = df['RSI'].iloc[-2]
	if tipo_señal == "LONG":
		if rsi > 50 and rsi < 65:
			score += obtener_score_matriz("momentum", "rsi_favorable_alto", "LONG")
		if rsi < 35:
			score += obtener_score_matriz("momentum", "rsi_favorable_bajo", "LONG")
	elif tipo_señal == "SHORT":
		if rsi < 50 and rsi > 35:
			score += obtener_score_matriz("momentum", "rsi_favorable_alto", "SHORT")
		if rsi > 70:
			score += obtener_score_matriz("momentum", "rsi_favorable_bajo", "SHORT")
	return score

def penalizar_short_sobreventa_extrema(df, tipo_señal):
	if tipo_señal != "SHORT" or len(df) < 50:
		return 0
	rsi = df["RSI"].iloc[-2]
	close = df["close"].iloc[-2]
	ema21 = df["EMA_21"].iloc[-2]
	bb_mid = (df["BB_upper"].iloc[-2] + df["BB_lower"].iloc[-2]) / 2
	dist_ema = abs(close - ema21) / max(ema21, 1e-9)

	score = 0
	# RSI muy bajo + alejamiento grande de EMA21 ⇒ tarde para “perseguir” caída
	if rsi < 30 and dist_ema > 0.05:
		score += obtener_score_matriz("sobreventa_extrema", "short_rsi30_dist_ema", "SHORT")
	# Precio bajo banda media de Bollinger + RSI subiendo ⇒ rebote inminente
	if rsi > df["RSI"].iloc[-3] and close < bb_mid and rsi < 45:
		score += obtener_score_matriz("sobreventa_extrema", "short_rebote_bb", "SHORT")
	return score

def penalizar_fakeout(df, tipo_señal):
	score = 0

	if df is None or len(df) < 30:
		return 0

	close = df["close"].iloc[-2]
	volumen = df["volume"].iloc[-2]
	volumen_prom = df["volume"].rolling(20).mean().iloc[-3]

	resistencia = df["high"].rolling(20).max().iloc[-3]
	soporte = df["low"].rolling(20).min().iloc[-3]

	if tipo_señal == "LONG":
		ruptura = close > resistencia * 1.01
		sin_volumen = volumen < volumen_prom * 1.5
		rebote_volumen = df["low"].iloc[-2] < resistencia and volumen > volumen_prom * 1.5

		if ruptura and sin_volumen:
			score += obtener_score_matriz("fakeouts", "ruptura_sin_volumen", "LONG")
		if df["low"].iloc[-2] < resistencia:
			score += obtener_score_matriz("fakeouts", "posible_fakeout", "LONG")
		if rebote_volumen:
			score += obtener_score_matriz("fakeouts", "rebote_con_volumen", "LONG")

	elif tipo_señal == "SHORT":
		ruptura = close < soporte * 0.99
		sin_volumen = volumen < volumen_prom * 1.5
		rebote_volumen = df["high"].iloc[-2] > soporte and volumen > volumen_prom * 1.5

		if ruptura and sin_volumen:
			score += obtener_score_matriz("fakeouts", "ruptura_sin_volumen", "SHORT")
		if df["high"].iloc[-2] > soporte:
			score += obtener_score_matriz("fakeouts", "posible_fakeout", "SHORT")
		if rebote_volumen:
			score += obtener_score_matriz("fakeouts", "rebote_con_volumen", "SHORT")

	return score



def penalizacion_cruce_ema_alcista(df, tipo_señal):
	score = 0

	try:
		ema20 = df["EMA_20"].iloc[-2]
		ema50 = df["EMA_50"].iloc[-2]
		close = df["close"].iloc[-2]

		if tipo_señal == "SHORT" and ema20 > ema50 and close > ema20:
			score += obtener_score_matriz("cruces_y_confirmaciones", "cruce_ema_alcista_en_short", "SHORT")
	except Exception as e:
		print(f"⚠️ Error en penalizacion_cruce_ema_alcista: {e}")
		return score

	return score

def penalizacion_volumen_fuerte_vela_alcista(df, tipo_señal):
	score = 0

	try:
		if df is None or df.empty or len(df) < 2:
			return 0

		vela = df.iloc[-2]
		cuerpo = abs(vela["close"] - vela["open"])
		sombra = vela["high"] - vela["low"] - cuerpo
		volumen = vela["volume"]
		volumen_promedio = df["volume"].rolling(20).mean().iloc[-2]

		if tipo_señal == "SHORT" and volumen > volumen_promedio * 1.5 and cuerpo > sombra:
			score += obtener_score_matriz("velas", "short_contra_vela_alcista_con_volumen", "SHORT")

	except Exception as e:
		print(f"⚠️ Error en penalizacion_volumen_fuerte_vela_alcista: {e}")
		return score

	return score

def penalizar_long_post_spike_rechazo(df, tipo_señal):
	score = 0
	if tipo_señal != "LONG" or len(df) < 2:
		return 0

	vela = df.iloc[-2]
	open_ = vela['open']
	close = vela['close']
	high = vela['high']
	low = vela['low']
	rsi = vela.get("RSI", 50)
	vol = vela['volume']
	vol_mean = df["volume"].rolling(20).mean().iloc[-2]

	cuerpo = abs(close - open_)
	mecha_superior = high - max(open_, close)
	rango_total = high - low

	# Condiciones de penalización
	if (
		close < high * 0.995 and  # no cerró cerca del máximo
		mecha_superior > cuerpo * 1.5 and  # hay rechazo superior claro
		cuerpo / rango_total > 0.6 and  # cuerpo dominante (spike)
		rsi > 65 and  # sobrecompra o cerca
		vol < vol_mean * 1.2  # sin volumen de continuación
	):
		score += obtener_score_matriz("riesgos_timing", "long_post_spike_rechazo", "LONG")

	return score

def penalizar_volumen_contextual(df, tipo_señal):
	score = 0
	vol = df['volume'].iloc[-2]
	vol_mean = df['volume'].rolling(20).mean().iloc[-2]
	close = df['close'].iloc[-2]
	open_ = df['open'].iloc[-2]
	cuerpo = close - open_

	# 1. Volumen bajo general
	if tipo_señal == "LONG" and vol < vol_mean:
		score += obtener_score_matriz("volumen", "volumen_bajo", "LONG")
	if tipo_señal == "SHORT" and vol < vol_mean * 0.8:
		score += obtener_score_matriz("volumen", "volumen_bajo", "SHORT")

	# 2. Vela verde en SHORT con volumen fuerte
	if tipo_señal == "SHORT" and cuerpo > 0 and vol > vol_mean * 1.5:
		score += obtener_score_matriz("volumen_engañoso", "volumen_en_vela_verde", "SHORT")

	# 3. Vela roja en LONG con volumen fuerte
	if tipo_señal == "LONG" and close < open_ and vol > vol_mean * 1.5:
		score += obtener_score_matriz("volumen_engañoso", "volumen_anomalo", "LONG")

	# 4. Vela verde en SHORT con volumen fuerte
	if tipo_señal == "SHORT" and close > open_ and vol > vol_mean * 1.5:
		score += obtener_score_matriz("volumen_engañoso", "volumen_anomalo", "SHORT")

	# 5. Ruptura sin volumen
	vol_recent = df["volume"].iloc[-4:-1]
	if tipo_señal == "LONG" and vol < vol_recent.mean():
		score += obtener_score_matriz("volumen_engañoso", "ruptura_sin_volumen", "LONG")

	# 6. SHORT sin volumen de venta
	vol_prev = df["volume"].iloc[-3]
	if tipo_señal == "SHORT" and vol < vol_prev and close > open_:
		score += obtener_score_matriz("volumen_engañoso", "short_sin_volumen_de_venta", "SHORT")

	# 7. Acumulación alcista en SHORT (velas verdes + volumen creciente)
	ultimas = df.iloc[-5:]
	verdes = sum(ultimas["close"] > ultimas["open"])
	vol_creciendo = all(ultimas["volume"].diff().iloc[1:] > 0)
	if tipo_señal == "SHORT" and verdes >= 4 and vol_creciendo:
		score += obtener_score_matriz("volumen_engañoso", "acumulacion_volumen_alcista", "SHORT")

	return score

def detectar_rechazos_repetidos(df, tipo_señal):
	if len(df) < 6:
		return 0

	df_recent = df.iloc[-6:]
	score = 0
	rechazos = 0

	for row in df_recent.itertuples():
		open_ = row.open
		close = row.close
		high = row.high
		low = row.low
		cuerpo = abs(close - open_)
		rango = high - low if high != low else 1e-6

		mecha_sup = high - max(close, open_)
		mecha_inf = min(close, open_) - low

		if tipo_señal == "LONG" and mecha_sup > cuerpo * 1.5 and mecha_sup / rango > 0.5:
			rechazos += 1
		elif tipo_señal == "SHORT" and mecha_inf > cuerpo * 1.5 and mecha_inf / rango > 0.5:
			rechazos += 1

	if rechazos >= 3:
		score += obtener_score_matriz("rechazos_y_sombras", "rechazos_multiples", tipo_señal)

	return score

def evaluar_velas_complejas(df, tipo_señal):
	score = 0
	if len(df) < 2:
		return 0

	vela = df.iloc[-2]
	close, open_ = vela['close'], vela['open']
	high, low = vela['high'], vela['low']
	cuerpo = abs(close - open_)
	rango = high - low if high != low else 1e-12

	# 1. Vela fuerte
	cuerpo_pct = cuerpo / rango
	es_verde = close > open_
	es_roja = close < open_
	if cuerpo_pct > 0.6:
		if tipo_señal == "LONG" and es_verde:
			score += obtener_score_matriz("velas", "vela_fuerte", "LONG")
		elif tipo_señal == "SHORT" and es_roja:
			score += obtener_score_matriz("velas", "vela_fuerte", "SHORT")

	# 2. Vela sin rango
	thr_pct = 0.0005
	if close > 0:
		rango_pct = rango / close
		if rango_pct < thr_pct:
			score += obtener_score_matriz("velas", "vela_sin_rango", "LONG")
			score += obtener_score_matriz("velas", "vela_sin_rango", "SHORT")
	else:
		# close inválido => tratala como sin rango
		score += obtener_score_matriz("velas", "vela_sin_rango", "LONG")
		score += obtener_score_matriz("velas", "vela_sin_rango", "SHORT")

	# 3. Vela indecisa (doji)
	if cuerpo_pct < 0.3:
		score += obtener_score_matriz("velas", "vela_indecisa", "LONG")
		score += obtener_score_matriz("velas", "vela_indecisa", "SHORT")

	# 4. Rechazo por sombra larga
	sombra_sup = high - max(close, open_)
	sombra_inf = min(close, open_) - low
	if tipo_señal == "LONG" and sombra_sup > cuerpo:
		score += obtener_score_matriz("velas", "rechazo_superior_en_long", "LONG")
	if tipo_señal == "SHORT" and sombra_inf > cuerpo:
		score += obtener_score_matriz("velas", "rechazo_inferior_en_short", "SHORT")

	# 5. Envolvente alcista (solo penaliza SHORT)
	if tipo_señal == "SHORT":
		vela_1 = df.iloc[-3]
		if (
			vela_1["close"] < vela_1["open"] and
			close > open_ and
			close > vela_1["open"] and
			open_ < vela_1["close"]
		):
			score += obtener_score_matriz("velas_avanzadas", "envolvente_alcista", "SHORT")

	# 6. Congestión sucia (sombra sup e inf > cuerpo)
	if sombra_sup > cuerpo and sombra_inf > cuerpo and tipo_señal == "LONG":
		score += obtener_score_matriz("velas_conflictivas", "vela_en_congestion", "LONG")

	# 7. Sombra contraria exagerada
	if tipo_señal == "LONG" and sombra_inf > cuerpo * 2:
		score += obtener_score_matriz("velas_conflictivas", "sombra_opuesta", "LONG")
	elif tipo_señal == "SHORT" and sombra_sup > cuerpo * 2:
		score += obtener_score_matriz("velas_conflictivas", "sombra_opuesta", "SHORT")
  
	# 8. Tamaño de vela
	if len(df) >= 21:
		rango_actual = high - low
		rango_promedio = (df['high'] - df['low']).rolling(20).mean().iloc[-2]
		
		if rango_actual > rango_promedio * 2:
			if tipo_señal == "LONG" and close > open_:
				score += obtener_score_matriz("velas_conflictivas", "vela_impulsiva", "LONG")
			elif tipo_señal == "SHORT" and close < open_:
				score += obtener_score_matriz("velas_conflictivas", "vela_impulsiva", "SHORT")
		elif rango_actual < rango_promedio * 0.5:
			score += obtener_score_matriz("velas_conflictivas", "vela_baja", "LONG")
			score += obtener_score_matriz("velas_conflictivas", "vela_baja", "SHORT")

	return score

def evaluar_zona_soporte_resistencia(df, tipo_señal):
	score = 0
	close = df["close"].iloc[-2]
	open_ = df["open"].iloc[-2]
	low = df["low"].iloc[-2]
	high = df["high"].iloc[-2]
	rsi = df["RSI"].iloc[-2]
	vol = df["volume"].iloc[-2]
	vol_mean = df["volume"].rolling(20).mean().iloc[-2]

	# --- Zonas clave ---
	resistencias = detectar_resistencias(df)
	soportes = detectar_soportes(df)

	# 1. Resistencia cerca (LONG)
	if tipo_señal == "LONG":
		for r in resistencias:
			if abs(close - r) / close < 0.005:
				score += obtener_score_matriz("soportes_y_resistencias", "resistencia_cerca", "LONG")

	# 2. Soporte cerca (SHORT)
	if tipo_señal == "SHORT":
		for s in soportes:
			if abs(close - s) / close < 0.005:
				score += obtener_score_matriz("soportes_y_resistencias", "soporte_cerca", "SHORT")

	# 3. Rechazo fuerte en soporte (SHORT)
	if tipo_señal == "SHORT":
		sombra_inf = min(close, open_) - low
		cuerpo = abs(close - open_)
		if sombra_inf > cuerpo * 1.5 and close > df["BB_lower"].iloc[-2]:
			score += obtener_score_matriz("soportes_y_resistencias", "short_sobre_soporte_con_rechazo", "SHORT")

	# 4. SHORT encima de soporte con rechazo
	if tipo_señal == "SHORT":
		sombra_inferior = close - low if close > open_ else open_ - low
		for soporte in soportes:
			if abs(close - soporte) / close < 0.01 and sombra_inferior > abs(close - open_) * 1.2:
				score += obtener_score_matriz("soportes_y_resistencias", "short_en_soporte", "SHORT")

	# 5. Resistencia + RSI alto + volumen débil (LONG)
	if tipo_señal == "LONG":
		for r in resistencias:
			if abs(close - r) / close < 0.005 and rsi > 65 and vol < vol_mean:
				score += obtener_score_matriz("soportes_y_resistencias", "resistencia_con_rsi_alto", "LONG")

	# 6. Zona de rechazo en zona de órdenes
	zona_alta = df["high"].iloc[-5:-1].max()
	zona_baja = df["low"].iloc[-5:-1].min()
	if tipo_señal == "LONG" and close > zona_alta * 0.995:
		score += obtener_score_matriz("zona_estructural_deficiente", "zona_ordenes_rechazo", "LONG")
	elif tipo_señal == "SHORT" and close < zona_baja * 1.005:
		score += obtener_score_matriz("zona_estructural_deficiente", "zona_ordenes_rechazo", "SHORT")

	return score

def penalizar_agotamiento_estructura(df, tipo_señal):
	score = 0
	ultimas_velas = df[-6:]
	velas_verdes = sum(ultimas_velas["close"] > ultimas_velas["open"])
	velas_rojas = sum(ultimas_velas["close"] < ultimas_velas["open"])
	volumen_reciente = df['volume'].rolling(5).mean().iloc[-2]
	volumen_20 = df['volume'].rolling(20).mean().iloc[-2]
	rsi = df["RSI"].iloc[-2]
	
	if len(df) < 6:
		return 0

	# 1. LONG con 5 velas verdes consecutivas
	if tipo_señal == "LONG" and velas_verdes >= 5:
		score += obtener_score_matriz("riesgos_de_agotamiento", "agotamiento_alcista", "LONG")

	# 2. LONG tras 4+ subas seguidas (sin pullback)
	if tipo_señal == "LONG" and df["close"].iloc[-4] < df["close"].iloc[-3] < df["close"].iloc[-2]:
		score += obtener_score_matriz("riesgos_de_agotamiento","sin_pullback_previo","LONG")

	# 3. LONG con RSI > 65 y sin velas rojas + volumen débil
	if tipo_señal == "LONG" and velas_rojas == 0 and volumen_reciente < volumen_20 and rsi > 65:
		score += obtener_score_matriz("riesgo_timing", "long_sin_retroceso", "LONG")

	# 4. LONG con 4 de 5 velas verdes (extensión alcista)
	if tipo_señal == "LONG" and velas_verdes >= 4:
		score += obtener_score_matriz("riesgos_de_agotamiento", "extension_alcista", "LONG")

	# 5. Entrada tardía por RSI alto y alejado de EMA
	ema21 = df["EMA_21"].iloc[-2]
	close = df["close"].iloc[-2]
	if tipo_señal == "LONG" and rsi > 70 and close > ema21 * 1.04:
		score += obtener_score_matriz("riesgos_timing", "entrada_tardia_long_alta", "LONG")
	if tipo_señal == "LONG" and rsi > 75 and df["MACD"].iloc[-2] < df["MACD_signal"].iloc[-2]:
		score += obtener_score_matriz("riesgos_timing", "entrada_tardia_long_baja", "LONG")

	return score


def penalizacion_estructura_alcista(df, tipo_señal):
	score = 0
	rsi = df["RSI"].iloc[-2]
	adx = df["ADX"].iloc[-2]
	ema20 = df["EMA_20"].iloc[-2]
	ema50 = df["EMA_50"].iloc[-2]
	close = df["close"].iloc[-2]
 
	if tipo_señal == "SHORT" and ema20 > ema50 and close > ema20 and rsi > 55:
		score += obtener_score_matriz("estructura_mercado", "short_contra_estructura_alcista_fuerte", "SHORT")
	
	return score

def evaluar_bollinger(df, tipo_señal):
	score = 0
	close = df['close'].iloc[-2]
	bb_upper = df['BB_upper'].iloc[-2]
	bb_lower = df['BB_lower'].iloc[-2]
	bb_middle = (bb_upper + bb_lower) / 2

	if tipo_señal == "LONG" and close < bb_middle:
		score += obtener_score_matriz("indicadores_clasicos", "bollinger_entrada", "LONG")
	elif tipo_señal == "SHORT" and close > bb_middle:
		score += obtener_score_matriz("indicadores_clasicos", "bollinger_entrada", "SHORT")
	return score

def evaluar_rebotes(df, tipo_señal):
	score = 0
	vela = df.iloc[-2]
	if tipo_señal == "LONG" and vela['EMA_9'] > vela['EMA_21'] and vela['close'] > vela['EMA_21']:
		score += obtener_score_matriz("rebotes_y_confluencias", "rebote_sobre_ema21", "LONG")
	if tipo_señal == "SHORT" and vela['EMA_9'] < vela['EMA_21'] and vela['close'] < vela['EMA_21']:
		score += obtener_score_matriz("rebotes_y_confluencias", "rebote_sobre_ema21", "SHORT")
	return score

def detectar_agotamiento_alcista(df, tipo_señal):
	score = 0
	verdes = 0
	volumen_decreciente = True

	for i in range(-3, 0):
		if df['close'].iloc[i] > df['open'].iloc[i]:
			verdes += 1
		if i < -1 and df['volume'].iloc[i+1] > df['volume'].iloc[i]:
			volumen_decreciente = False

	if tipo_señal == "SHORT" and verdes >= 2 and volumen_decreciente:
		score += obtener_score_matriz("estructura_mercado", "agotamiento_alcista_con_volumen_debil", "SHORT")

	return score

def evaluar_adx(df):
	adx = df['ADX'].iloc[-2]
	score = 0
	if adx > 30:
		score += obtener_score_matriz("momentum", "adx_fuerte", "LONG")
		score += obtener_score_matriz("momentum", "adx_fuerte", "SHORT")
	elif adx > 20:
		score += obtener_score_matriz("momentum", "adx_debil", "LONG")
		score += obtener_score_matriz("momentum", "adx_debil", "SHORT")
	return score

def evaluar_consolidacion(df, tipo_señal):
	score = 0
	rango_pct = (df['high'].rolling(10).max() - df['low'].rolling(10).min()) / df['close']
	if rango_pct.iloc[-2] < 0.015:
		if tipo_señal == "LONG":
			score += obtener_score_matriz("consolidacion_rango", "consolidacion", "LONG")
		elif tipo_señal == "SHORT" and rango_pct.iloc[-2] < 0.02:
			score += obtener_score_matriz("consolidacion_rango", "consolidacion", "SHORT")  # por ejemplo, penalizar más short si querés evitar shorts en rango
	return score

def calcular_heikin_ashi(df):
	ha_df = df.copy()
	ha_df['HA_close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
	ha_df['HA_open'] = (df['open'].shift(1) + df['close'].shift(1)) / 2
	ha_df['HA_high'] = ha_df[['HA_open', 'HA_close', 'high']].max(axis=1)
	ha_df['HA_low'] = ha_df[['HA_open', 'HA_close', 'low']].min(axis=1)
	return ha_df

def evaluar_heikin_ashi(df, tipo_señal):
	ha = calcular_heikin_ashi(df)
	ultimas = ha.iloc[-2:]
	score = 0
	if tipo_señal == "LONG" and all(ultimas["HA_close"] > ultimas["HA_open"]):
		score += obtener_score_matriz("indicadores_clasicos", "heikin_ashi", "LONG")
	elif tipo_señal == "SHORT" and all(ultimas["HA_close"] < ultimas["HA_open"]):
		score += obtener_score_matriz("indicadores_clasicos", "heikin_ashi", "SHORT")
	return score

def evaluar_spike(df, tipo_señal):
	score = 0
	cambio = df['close'].iloc[-2] - df['close'].iloc[-3]
	pct_cambio = abs(cambio) / df['close'].iloc[-3]

	if pct_cambio > 0.05:
		if tipo_señal == "LONG" and cambio > 0:
			score += obtener_score_matriz("volatilidad", "spike_inesperado", "LONG")  # spike alcista → riesgo de trampa para LONG
		elif tipo_señal == "SHORT" and cambio < 0:
			score += obtener_score_matriz("volatilidad", "spike_inesperado", "SHORT")  # spike bajista → riesgo de rebote o manipulación

	return score

def penalizar_rsi_rebote(df, tipo_señal):
	score = 0
	rsi_actual = df["RSI"].iloc[-2]
	rsi_anterior = df["RSI"].iloc[-3]
	if tipo_señal == "SHORT" and rsi_actual > rsi_anterior and rsi_actual < 45:
		score += obtener_score_matriz("divergencias_y_reversiones", "rsi_rebote_short", "SHORT")
	return score

def penalizar_sombra_inferior_larga(df, tipo_señal):
	score = 0
	try:
		vela = df.iloc[-2]
		cuerpo = abs(vela['close'] - vela['open'])
		sombra_inferior = vela['open'] - vela['low'] if vela['close'] > vela['open'] else vela['close'] - vela['low']
		if tipo_señal == "SHORT" and sombra_inferior > cuerpo * 1.5:
			score += obtener_score_matriz("rechazos_y_sombras", "sombra_inferior_larga", "SHORT")
	except Exception as e:
		print(f"⚠️ Error en penalizar_sombra_inferior_larga: {e}")
	return score

def evaluar_reversion(df, tipo_señal):
	velas = df.iloc[-3:]
	score = 0
	if tipo_señal == "SHORT" and all(velas["close"] > velas["open"]) and velas["volume"].mean() < df["volume"].mean():
		score += obtener_score_matriz("divergencias_y_reversiones", "reversion_fallida", "SHORT")
	if tipo_señal == "LONG" and all(velas["close"] < velas["open"]) and velas["volume"].mean() < df["volume"].mean():
		score += obtener_score_matriz("divergencias_y_reversiones", "reversion_fallida", "LONG")
	return score

def evaluar_fomo(df, tipo_señal): 
	score = 0
	ultima = df.iloc[-2]
	atr = df["ATR"].iloc[-2]
	volumen_promedio = df["volume"].rolling(20).mean().iloc[-2]

	if (ultima["close"] - ultima["open"]) > atr * 1.5 and ultima["volume"] < volumen_promedio:
		if tipo_señal == "LONG":
			score += obtener_score_matriz("riesgos_de_agotamiento", "fomo_entrada", "LONG")
	return score

def evaluar_bonus_rsi_cruce_50(df, tipo_señal):
	score = 0
	if tipo_señal == "LONG" and df["RSI"].iloc[-3] < 50 and df["RSI"].iloc[-2] > 50:
		score += obtener_score_matriz("divergencias_y_cruces", "rsi_cruce_50", "LONG")
	return score

def evaluar_bonus_martillo(df, tipo_señal):
	score = 0

	ultima = df.iloc[-2]
	low_rolling = df["low"].rolling(5).min().iloc[-2]

	if tipo_señal == "LONG" and ultima["close"] > ultima["open"] and ultima["low"] < low_rolling:
		score += obtener_score_matriz("velas_avanzadas", "martillo", "LONG")

	return score

def penalizar_divergencia_oculta(df, tipo_señal):
	score = 0
	ultima = df.iloc[-2]
	rsi_cae = ultima["RSI"] < df["RSI"].iloc[-3]
	ema9_sube = ultima["EMA_9"] > df["EMA_9"].iloc[-3]

	if tipo_señal == "SHORT" and ema9_sube and rsi_cae:
		score += obtener_score_matriz("divergencias_y_cruces", "divergencia_oculta", "SHORT")
	return score

def penalizar_distancia_ema21(df, tipo_señal):
	score = 0
	ultima = df.iloc[-2]
	dist_ema21 = abs(ultima["close"] - ultima["EMA_21"]) / ultima["EMA_21"]

	if dist_ema21 > 0.06:
		score += obtener_score_matriz("alejamiento_ema", "distancia_ema21", "LONG")
		score += obtener_score_matriz("alejamiento_ema", "distancia_ema21", "SHORT")

	if tipo_señal == "LONG" and ultima["RSI"] > 70 and dist_ema21 > 0.05:
		score += obtener_score_matriz("alejamiento_ema", "sobreextension_ema21_long", "LONG")
	return score

def evaluar_macd(df, tipo_señal):
	score = 0
	ultima = df.iloc[-2]
	if tipo_señal == "LONG" and ultima["MACD"] > ultima["MACD_signal"]:
		score += obtener_score_matriz("indicadores_clasicos", "macd_confirmation", "LONG")
	elif tipo_señal == "SHORT" and ultima["MACD"] < ultima["MACD_signal"]:
		score += obtener_score_matriz("indicadores_clasicos", "macd_confirmation", "SHORT")
	return score

def evaluar_ema_crossover(df, tipo_señal):
	score = 0
	ultima = df.iloc[-2]
	if tipo_señal == "LONG" and ultima["EMA_20"] > ultima["EMA_50"]:
		score += SCORE_WEIGHTS.get("ema_crossover", 0)
	elif tipo_señal == "SHORT" and ultima["EMA_20"] < ultima["EMA_50"]:
		score += SCORE_WEIGHTS.get("ema_crossover", 0)
	return score

def evaluar_vela_bajista(df, tipo_señal):
	score = 0
	if tipo_señal == "SHORT":
		ultima = df.iloc[-2]
		ultimas_velas = df[-6:]
		velas_rojas = sum(ultimas_velas["close"] < ultimas_velas["open"])
		if velas_rojas >= 4:
			score += obtener_score_matriz("velas", "presion_vendedora_reciente", "SHORT")
		
		if ultima["EMA_9"] < ultima["EMA_21"] and ultima["close"] < ultima["EMA_21"]:
			score += obtener_score_matriz("cruces_y_confirmaciones", "confirmacion_bajista_ema", "SHORT")
		
		if ultima["RSI"] < df["RSI"].iloc[-3] and ultima["RSI"] < 50:
			score += obtener_score_matriz("momentum", "confirmacion_bajista_ema", "SHORT")
   
		if df['EMA_9'].iloc[-2] < df['EMA_21'].iloc[-2] and ultima['RSI'] < 45:
			score += obtener_score_matriz("cruces_y_confirmaciones", "ema_bajista_y_rsi_bajo", "SHORT")
		if df['MACD'].iloc[-2] > df['MACD_signal'].iloc[-2]:
			score += obtener_score_matriz("cruces_y_confirmaciones", "macd_contra_short", "SHORT")
		
		score += detectar_caida_agresiva(df, tipo_señal)
	
	return score

def penalizar_rompimiento_resistencia(df, tipo_señal):
	score = 0
	high_rolling = df["high"].rolling(20).max().iloc[-3]
	close = df["close"].iloc[-2]
	if tipo_señal == "SHORT" and close > high_rolling * 1.01:
		score += obtener_score_matriz("soportes_y_resistencias", "short_post_rompimiento_resistencia", "SHORT")
		
	return score

def penalizar_divergencia_positiva(df, tipo_señal):
	score = 0
	rsi_sube = df["RSI"].iloc[-2] > df["RSI"].iloc[-3]
	macd_sube = df["MACD"].iloc[-2] > df["MACD"].iloc[-3]
	close_cae = df["close"].iloc[-2] < df["close"].iloc[-3]
	if tipo_señal == "SHORT" and close_cae and rsi_sube and macd_sube:
		score += obtener_score_matriz("divergencias_y_reversiones", "divergencia_positiva", "SHORT")
		
	return score

def penalizar_señal_contradicciones(df, tipo_señal):
	score = 0
	if tipo_señal == "LONG" and df["RSI"].iloc[-2] < df["RSI"].iloc[-3] and df["MACD"].iloc[-2] < df["MACD_signal"].iloc[-2]:
		score += obtener_score_matriz("riesgos_operativos", "contradiccion_rsi_macd", "LONG")
	if tipo_señal == "SHORT" and df["RSI"].iloc[-2] > df["RSI"].iloc[-3] and df["MACD"].iloc[-2] > df["MACD_signal"].iloc[-2]:
		score += obtener_score_matriz("riesgos_operativos", "contradiccion_rsi_macd", "SHORT")
	return score

def bonificacion_rompimiento_resistencia(df, tipo_señal):
	score = 0
	high_rolling = df["high"].rolling(20).max().iloc[-3]
	close = df["close"].iloc[-2]
	if tipo_señal == "LONG" and close > high_rolling * 1.01:
		score += obtener_score_matriz("rupturas_y_acumulacion", "rompimiento_resistencia", "LONG")
		
	return score

def bonificacion_vela_alcista_fuerte(df, tipo_señal):
	score = 0
	vela = df.iloc[-2]
	cuerpo = abs(vela["close"] - vela["open"])
	rango = vela["high"] - vela["low"]
	if tipo_señal == "LONG" and vela["close"] > vela["open"] and cuerpo / rango > 0.7:
		score += obtener_score_matriz("velas_avanzadas", "vela_fuerte_alcista", "LONG")
		
	return score

def bonificacion_rebote_ema(df, tipo_señal):
	score = 0
	close = df["close"].iloc[-2]
	ema20 = df["EMA_20"].iloc[-2]
	ema50 = df["EMA_50"].iloc[-2]
	
	if tipo_señal == "LONG":
		if abs(close - ema20) / ema20 < 0.01:
			score += 5
		if abs(close - ema50) / ema50 < 0.01:
			score += 3
		
	return score

def penalizar_ruptura_con_rechazo_visible(df, tipo_señal):
	score = 0
	close = df["close"].iloc[-2]
	open_ = df["open"].iloc[-2]
	high = df["high"].iloc[-2]
	low = df["low"].iloc[-2]

	cuerpo = abs(close - open_)
	mecha_superior = high - max(close, open_)
	rango_total = high - low

	if tipo_señal == "LONG" and cuerpo < 0.4 * rango_total and mecha_superior > 2 * cuerpo:
		score += obtener_score_matriz("rechazos_y_sombras", "rechazo_visible", "LONG")  # Penaliza si hay rechazo claro tras ruptura
	return score

def penalizar_long_con_rsi_en_sobrecompra(df, tipo_señal):
	score = 0
	rsi = df["RSI"].iloc[-2]
	if tipo_señal == "LONG" and rsi > 75:
		score += obtener_score_matriz("momentum", "long_con_rsi_sobrecompra", "LONG")
	return score

def penalizar_rango_previo_bajo(df):
	score = 0
	rangos = df["high"] - df["low"]
	rango_actual = rangos.iloc[-2]
	promedio_rango = rangos.iloc[-6:-1].mean()

	if rango_actual < 0.5 * promedio_rango:
		score += obtener_score_matriz("consolidacion_rango", "rango_previo_bajo", "LONG")
		score += obtener_score_matriz("consolidacion_rango", "rango_previo_bajo", "SHORT")
	return score

def penalizar_estructura_incompleta(df, tipo_señal):
	score = 0
	if len(df) < 6:
		return 0

	if tipo_señal == "LONG":
		if not (df["low"].iloc[-4] > df["low"].iloc[-5] and df["low"].iloc[-3] > df["low"].iloc[-4]):
			score += obtener_score_matriz("zona_estructural_deficiente","estructura_incompleta","LONG")
	elif tipo_señal == "SHORT":
		if not (df["high"].iloc[-4] < df["high"].iloc[-5] and df["high"].iloc[-3] < df["high"].iloc[-4]):
			score += obtener_score_matriz("zona_estructural_deficiente","estructura_incompleta","SHORT")
	return score

def bonificar_soporte_ascendente(df, tipo_señal):
	score = 0
	lows = df["low"].iloc[-4:]
	if tipo_señal == "LONG" and lows.is_monotonic_increasing:
		score += obtener_score_matriz("reversiones_neutras", "rebote_soporte_ascendente", "LONG")
	return score

def bonificar_rebote_sobre_zona_ema(df, tipo_señal):
	score = 0
	close = df["close"].iloc[-2]
	ema = df["EMA_50"].iloc[-2]

	if tipo_señal == "LONG" and abs(close - ema) / close < 0.005:  # 0.5% de diferencia
		score += obtener_score_matriz("rebotes_y_confluencias", "rebote_sobre_ema", "LONG")
	return score

def penalizar_tendencia_contraria_en_macro(df_h1, df_h4, tipo_señal):
	score = 0
	ema1 = df_h1["EMA_50"].iloc[-2]
	ema2 = df_h4["EMA_50"].iloc[-2]
	price_h1 = df_h1["close"].iloc[-2]
	price_h4 = df_h4["close"].iloc[-2]

	if tipo_señal == "LONG" and (price_h1 < ema1 or price_h4 < ema2):
		score += obtener_score_matriz("macro_estructura", "multiframe_contrario", "LONG")
	elif tipo_señal == "SHORT" and (price_h1 > ema1 or price_h4 > ema2):
		score += obtener_score_matriz("macro_estructura", "multiframe_contrario", "SHORT")
	return score

def penalizar_entrada_post_rebote_fuerte_contra_tendencia(df, tipo_señal):
	score = 0
	if len(df) < 6:
		return 0

	cambio_pct = (df["close"].iloc[-2] - df["close"].iloc[-6]) / df["close"].iloc[-6]

	if tipo_señal == "SHORT" and cambio_pct > 0.06:  # +6% en 5 velas
		score += obtener_score_matriz("riesgos_timing", "entrada_post_rebote", "SHORT")
	elif tipo_señal == "LONG" and cambio_pct < -0.06:
		score += obtener_score_matriz("riesgos_timing", "entrada_post_rebote", "LONG")
	return score

def bonificar_breakout_con_acumulacion_prev(df, tipo_señal):
	score = 0
	if len(df) < 6:
		return 0

	rango_lateral = (df["high"].iloc[-6:-1] - df["low"].iloc[-6:-1]).mean()
	cuerpo_ultima = abs(df["close"].iloc[-2] - df["open"].iloc[-2])
	direccion = df["close"].iloc[-2] > df["open"].iloc[-2]  # True = vela verde

	if cuerpo_ultima > rango_lateral * 1.5:
		if tipo_señal == "LONG" and direccion:
			score += obtener_score_matriz("breakouts_y_acumulacion", "breakout_con_acumulacion", "LONG")
		elif tipo_señal == "SHORT" and not direccion:
			score += obtener_score_matriz("breakouts_y_acumulacion", "breakout_con_acumulacion", "SHORT")
	return score

def penalizar_falsa_ruptura_con_mecha(df, tipo_señal):
	score = 0
	high = df["high"].iloc[-2]
	low = df["low"].iloc[-2]
	open_ = df["open"].iloc[-2]
	close = df["close"].iloc[-2]
	rango_total = high - low
	cuerpo = abs(close - open_)

	if rango_total == 0:
		return 0  # Previene división por cero

	# Detecta mecha alta o baja según el tipo_señal de señal
	if tipo_señal == "LONG":
		mecha_sup = high - max(open_, close)
		if mecha_sup > cuerpo * 1.5:
			score = obtener_score_matriz("velas_conflictivas", "mecha_falsa_ruptura", "LONG")

	elif tipo_señal == "SHORT":
		mecha_inf = min(open_, close) - low
		if mecha_inf > cuerpo * 1.5:
			score = obtener_score_matriz("velas_conflictivas", "mecha_falsa_ruptura", "SHORT")

	return score

def bonificar_estructura_higher_low(df, tipo_señal):
	score = 0
	if len(df) < 4:
		return 0

	if tipo_señal == "LONG":
		lows = df["low"].iloc[-4:]
		if lows.is_monotonic_increasing:
			score += obtener_score_matriz("reversiones_neutras", "rebote_higher_low", "LONG")

	elif tipo_señal == "SHORT":
		highs = df["high"].iloc[-4:]
		if highs.is_monotonic_decreasing:
			score += obtener_score_matriz("reversiones_neutras", "rebote_higher_low", "SHORT")

	return score

def penalizar_entrada_en_zona_sin_rango(df):
	score = 0
	rango_actual = df["high"].iloc[-2] - df["low"].iloc[-2]
	rango_promedio = (df["high"] - df["low"]).iloc[-6:-1].mean()

	if rango_actual < rango_promedio * 0.5:
		score += obtener_score_matriz("zona_estructural_deficiente", "zona_sin_rango", "LONG")
		score += obtener_score_matriz("zona_estructural_deficiente", "zona_sin_rango", "SHORT")
	return score

def penalizar_senal_post_explosion_volatilidad(df):
	score = 0
	rango_ult = (df["high"].iloc[-2] - df["low"].iloc[-2])
	rango_prev = (df["high"] - df["low"]).iloc[-6:-1].mean()

	if rango_ult > rango_prev * 2:
		score += obtener_score_matriz("riesgos_operativos", "entrada_post_explosion_volatilidad", "LONG")
		score += obtener_score_matriz("riesgos_operativos", "entrada_post_explosion_volatilidad", "SHORT")
	return score

def bonificar_rompimiento_con_cierre_fuera_del_rango(df, tipo_señal):
	score = 0
	cierre_actual = df["close"].iloc[-2]
	max_prev = df["high"].iloc[-6:-1].max()
	min_prev = df["low"].iloc[-6:-1].min()

	if tipo_señal == "LONG" and cierre_actual > max_prev:
		score += obtener_score_matriz("breakouts_y_acumulacion", "ruptura_con_cierre_fuera", "LONG")
	elif tipo_señal == "SHORT" and cierre_actual < min_prev:
		score += obtener_score_matriz("breakouts_y_acumulacion", "ruptura_con_cierre_fuera", "SHORT")
	return score

def penalizar_senal_sin_volumen_confirmacion(df):
	score = 0
	volumen = df["volume"].iloc[-2]
	promedio_vol = df["volume"].iloc[-6:-1].mean()

	if volumen < promedio_vol * 0.8:
		score += obtener_score_matriz("riesgos_operativos", "sin_volumen_confirmacion", "LONG")
		score += obtener_score_matriz("riesgos_operativos", "sin_volumen_confirmacion", "SHORT")
	return score

def penalizar_long_con_bajada_en_1h(df_h1, tipo_señal):
	score = 0
	# Penaliza si 3 de las últimas 4 velas H1 fueron rojas
	velas_rojas = (df_h1["close"] < df_h1["open"]).iloc[-4:]
	if tipo_señal == "LONG" and velas_rojas.sum() >= 3:
		score += obtener_score_matriz("rebotes_multiframe", "long_con_bajada_en_1h", "LONG")
	return score

def penalizar_senal_con_volatilidad_irregular(df):
	score = 0
	rangos = (df["high"] - df["low"]).iloc[-5:]
	if rangos.std() > rangos.mean():
		score += obtener_score_matriz("condiciones_debilidad", "volatilidad_irregular", "LONG")
		score += obtener_score_matriz("condiciones_debilidad", "volatilidad_irregular", "SHORT")
	return score

def bonificar_pullback_consolida_y_rompe(df, tipo_señal):
	score = 0
	vela_anterior_chica = (df["high"].iloc[-3] - df["low"].iloc[-3]) < (
		df["high"].iloc[-6:-2].mean() - df["low"].iloc[-6:-2].mean()
	)
	vela_actual_larga = (df["high"].iloc[-2] - df["low"].iloc[-2]) > (
		df["high"].iloc[-3] - df["low"].iloc[-3]
	) * 1.5

	if tipo_señal == "LONG" and vela_anterior_chica and vela_actual_larga:
		score += obtener_score_matriz("pullbacks", "pullback_rompe", "LONG")
	return score

def bonificar_ruptura_con_volumen_y_cierre_fuerte(df, tipo_señal):
	score = 0
	close = df["close"].iloc[-2]
	open_ = df["open"].iloc[-2]
	high = df["high"].iloc[-2]
	low = df["low"].iloc[-2]
	volumen = df["volume"].iloc[-2]
	vol_avg = df["volume"].iloc[-6:-1].mean()

	cuerpo = abs(close - open_)
	rango_total = high - low

	if tipo_señal == "LONG":
		mecha_sup = high - max(close, open_)
		if cuerpo > 0.7 * rango_total and mecha_sup < 0.2 * cuerpo and volumen > vol_avg:
			score += obtener_score_matriz("breakouts_confirmados", "rompimiento_con_volumen_fuerte", "LONG")

	elif tipo_señal == "SHORT":
		mecha_inf = min(close, open_) - low
		if cuerpo > 0.7 * rango_total and mecha_inf < 0.2 * cuerpo and volumen > vol_avg:
			score += obtener_score_matriz("breakouts_confirmados", "rompimiento_con_volumen_fuerte", "SHORT")

	return score

def penalizar_volatilidad_disparada(df):
	score = 0
	atr = df["ATR"]
	if len(atr) < 6:
		return 0

	if atr.iloc[-2] > 2 * atr.iloc[-6]:
		score += obtener_score_matriz("volatilidad", "volatilidad_disparada", "LONG")
		score += obtener_score_matriz("volatilidad", "volatilidad_disparada", "SHORT")
	return score

def penalizar_adx_decreciente(df):
	score = 0
	adx = df["ADX"]
	if len(adx) < 4:
		return 0
	
	if adx.iloc[-2] < adx.iloc[-3] < adx.iloc[-4]:
		score += obtener_score_matriz("volatilidad", "adx_decreciente", "LONG")
		score += obtener_score_matriz("volatilidad", "adx_decreciente", "SHORT")
	return score

def penalizar_multiframe_estructura_alcista(df_1h, df_4h, tipo_señal):
	score = 0
	if tipo_señal == "SHORT":
		try:
			if df_1h is not None and df_1h["close"].iloc[-2] > df_1h["EMA_20"].iloc[-2]:
				score += obtener_score_matriz("macro_estructura", "estructura_multiframe_alcista_1h", "SHORT")
			if df_4h is not None and df_4h["close"].iloc[-2] > df_4h["EMA_20"].iloc[-2]:
				score += obtener_score_matriz("macro_estructura", "estructura_multiframe_alcista_4h", "SHORT")
		except:
			pass
	return score

def evaluar_sobrecompra_con_rechazo(df, tipo_señal):
	score = 0
	if tipo_señal == "SHORT":
		vela = df.iloc[-2]
		rsi = df['RSI'].iloc[-2]
		sombra_sup = vela['high'] - max(vela['close'], vela['open'])
		cuerpo = abs(vela['close'] - vela['open'])

		if rsi > 70 and sombra_sup > cuerpo * 1.5:
			score += obtener_score_matriz("rechazos_y_sombras", "rechazo_rsi_sobrecompra", "SHORT")  # rechazo desde sobrecompra + mecha larga = buena señal bajista
	return score

def penalizar_agotamiento_alcista(df, tipo_señal):
	score = 0
	ultimas_velas = df[-6:]
	velas_verdes = sum(ultimas_velas["close"] > ultimas_velas["open"])
	if tipo_señal == "LONG" and velas_verdes >= 5:
		score += obtener_score_matriz("riesgos_de_agotamiento", "velas_verdes_excesivas", "LONG")
	return score

def bonificar_rebote_en_soporte(df, tipo_señal):
	score = 0
	soportes = detectar_soportes(df)
	close = df["close"].iloc[-2]
	low = df["low"].iloc[-2]
	open_ = df["open"].iloc[-2]
	sombra_larga = (open_ - low if close > open_ else close - low) > abs(close - open_) * 1.5

	if tipo_señal == "LONG":
		for s in soportes:
			if abs(close - s) / close < 0.005 and sombra_larga:
				score += obtener_score_matriz("rebotes_y_confluencias", "rebote_en_soporte", "LONG")
	return score

def penalizar_micro_rango(df, tipo_señal):
	score = 0
	maximo = df["high"].rolling(5).max().iloc[-2]
	minimo = df["low"].rolling(5).min().iloc[-2]
	rango_pct = (maximo - minimo) / df["close"].iloc[-2]
	if tipo_señal == "LONG" and rango_pct < 0.007:
		score += obtener_score_matriz("condiciones_debilidad", "micro_rango", "LONG")
	return score

def penalizar_baja_volatilidad(df):
	score = 0
	atr = df["ATR"].iloc[-2]
	close = df["close"].iloc[-2]
	if atr / close < 0.004:
		score += obtener_score_matriz("volatilidad", "baja_volatilidad", "LONG")
		score += obtener_score_matriz("volatilidad", "baja_volatilidad", "SHORT")
	return score

def bonificar_conviccion_alta(df, tipo_señal):
	score = 0
	rsi = df["RSI"].iloc[-2]
	vol = df["volume"].iloc[-2]
	vol_mean = df["volume"].rolling(20).mean().iloc[-2]
	close = df["close"].iloc[-2]
	ema20 = df["EMA_20"].iloc[-2]
	
	if tipo_señal == "LONG" and 45 < rsi < 55 and vol > vol_mean * 1.2 and close > ema20:
		score += obtener_score_matriz("conviccion", "conviccion_alta", "LONG")
	return score

def penalizar_short_sin_rechazo_claro(df, tipo_señal):
	score = 0
	close = df["close"].iloc[-2]
	open_ = df["open"].iloc[-2]
	low = df["low"].iloc[-2]
	high = df["high"].iloc[-2]

	cuerpo = abs(close - open_)
	sombra_superior = high - max(close, open_)
	sombra_inferior = min(close, open_) - low

	if tipo_señal == "SHORT" and (sombra_superior < cuerpo or cuerpo > sombra_inferior * 1.5):
		score += obtener_score_matriz("velas_conflictivas", "vela_sin_rechazo_short", "SHORT")
	return score

def penalizar_short_sobre_soporte_activo(df, tipo_señal):
	"""
	Penaliza señales SHORT si el precio actual está sobre un soporte dinámico (EMA20 o EMA25),
	especialmente si hay un rebote reciente.
	"""
	score = 0
	if df is None or len(df) < 30 or tipo_señal != "SHORT":
		return 0

	close = df["close"].iloc[-2]
	low = df["low"].iloc[-2]

	# Soportes dinámicos
	ema20 = df["EMA_20"].iloc[-2] if "EMA_20" in df.columns else None
	ema25 = df["EMA_25"].iloc[-2] if "EMA_25" in df.columns else None
	ema50 = df["EMA_50"].iloc[-2] if "EMA_50" in df.columns else None

	# Rebote desde zona de soporte
	rebote_sobre_ema = (
		(ema20 and low <= ema20 <= close) or
		(ema25 and low <= ema25 <= close) or
		(ema50 and low <= ema50 <= close)
	)

	if rebote_sobre_ema:
		score += obtener_score_matriz("zona_peligrosa", "short_sobre_soporte", "SHORT")

	return score


def penalizar_short_en_estructura_alcista(df, tipo_señal):
	score = 0
	close = df["close"].iloc[-2]
	ema20 = df["EMA_20"].iloc[-2]
	ema50 = df["EMA_50"].iloc[-2]
	ema100 = df["EMA_100"].iloc[-2]

	if tipo_señal == "SHORT" and close > ema50 and ema20 > ema50 and ema50 > ema100:
		score += obtener_score_matriz("estructura_mercado", "short_en_estructura_alcista", "SHORT")
	return score

def penalizar_short_con_rebote_post_spike(df, tipo_señal):
	score = 0
	volumen = df["volume"].iloc[-2]
	volumen_promedio = df["volume"].rolling(20).mean().iloc[-2]
	volumen_max_ultimas = df["volume"].rolling(10).max().iloc[-3]  # spike reciente

	if tipo_señal == "SHORT" and volumen < volumen_promedio and volumen_max_ultimas > volumen * 3:
		score += obtener_score_matriz("rebote_post_spike", "short_post_spike", "SHORT")
	return score

def penalizar_short_adx_extremo(df, tipo_señal):
	score = 0
	if tipo_señal != "SHORT" or len(df) < 20:
		return 0
	adx = df["ADX"].iloc[-2]
	rsi = df["RSI"].iloc[-2]
	if adx > 60 and rsi < 35:  # dump extendido
		score += obtener_score_matriz("sobreventa_extrema", "short_adx60_rsi35", "SHORT")
	return score

def penalizar_atr_decreciente(df):
	score = 0
	atr_actual = df["ATR"].iloc[-2]
	atr_media_corta = df["ATR"].rolling(5).mean().iloc[-2]
	atr_media_larga = df["ATR"].rolling(15).mean().iloc[-2]

	if atr_actual < atr_media_corta < atr_media_larga:
		score += obtener_score_matriz("volatilidad", "atr_decreciente", "LONG")
		score += obtener_score_matriz("volatilidad", "atr_decreciente", "SHORT")
	return score

def bonificar_reversion_en_zona_neutra(df, tipo_señal):
	score = 0
	rsi = df["RSI"].iloc[-2]
	if 45 < rsi < 55:
		open_ = df["open"].iloc[-2]
		close = df["close"].iloc[-2]
		high = df["high"].iloc[-2]
		low = df["low"].iloc[-2]
		cuerpo = abs(close - open_)
		sombra_inferior = min(open_, close) - low
		sombra_superior = high - max(open_, close)
		if tipo_señal == "LONG" and sombra_inferior > cuerpo * 1.5:
			score += obtener_score_matriz("reversiones_neutras", "reversion_neutra_rsi", "LONG")
		if tipo_señal == "SHORT" and sombra_superior > cuerpo * 1.5:
			score += obtener_score_matriz("reversiones_neutras", "reversion_neutra_rsi", "SHORT")
	return score

def bonificar_rompimiento_consolidacion(df, tipo_señal):
	score = 0
	rango_alto = df["high"].rolling(10).max().iloc[-3]
	rango_bajo = df["low"].rolling(10).min().iloc[-3]
	volumen = df["volume"].iloc[-2]
	volumen_promedio = df["volume"].rolling(20).mean().iloc[-2]
	precio = df["close"].iloc[-2]

	if tipo_señal == "LONG" and precio > rango_alto and volumen > volumen_promedio * 1.2:
		score += obtener_score_matriz("rupturas_y_acumulacion", "rompimiento_consolidacion", "LONG")
	elif tipo_señal == "SHORT" and precio < rango_bajo and volumen > volumen_promedio * 1.2:
		score += obtener_score_matriz("rupturas_y_acumulacion", "rompimiento_consolidacion", "SHORT")
	return score

def bonificar_cruce_ema(df, tipo_señal):
	score = 0
	ema20 = df["EMA_20"].iloc[-2]
	ema50 = df["EMA_50"].iloc[-2]
	ema20_prev = df["EMA_20"].iloc[-3]
	ema50_prev = df["EMA_50"].iloc[-3]

	if tipo_señal == "LONG" and ema20_prev < ema50_prev and ema20 > ema50:
		score += obtener_score_matriz("cruces_y_confirmaciones", "ema_cruce_prev", "LONG")
	elif tipo_señal == "SHORT" and ema20_prev > ema50_prev and ema20 < ema50:
		score += obtener_score_matriz("cruces_y_confirmaciones", "ema_cruce_prev", "SHORT")
	return score

def bonificar_confluencia(df, tipo_señal):
	score = 0
	rsi = df["RSI"].iloc[-2]
	volumen = df["volume"].iloc[-2]
	volumen_promedio = df["volume"].rolling(20).mean().iloc[-2]
	open_ = df["open"].iloc[-2]
	close = df["close"].iloc[-2]
	cuerpo = abs(close - open_)

	if volumen > volumen_promedio * 1.2 and cuerpo > close * 0.008:
		if tipo_señal == "LONG" and 45 < rsi < 60:
			score += obtener_score_matriz("cruces_y_confirmaciones", "confluencia_tecnica", "LONG")
		elif tipo_señal == "SHORT" and 40 < rsi < 55:
			score += obtener_score_matriz("cruces_y_confirmaciones", "confluencia_tecnica", "SHORT")
	return score

def penalizar_incongruencia(df, tipo_señal):
	score = 0
	rsi = df["RSI"].iloc[-2]
	vol = df["volume"].iloc[-2]
	vol_mean = df["volume"].rolling(20).mean().iloc[-2]
	open_ = df["open"].iloc[-2]
	close = df["close"].iloc[-2]

	if tipo_señal == "LONG" and rsi > 70 and vol < vol_mean and abs(close - open_) < close * 0.005:
		score += obtener_score_matriz("debilidad_estructural", "incongruencia_tecnica", "LONG")  # señal sin fuerza
	return score

def detectar_setup_explosivo_alcista(df, tipo_señal):
	try:
		if df is None or len(df) < 50:
			return False

		if tipo_señal != "LONG":
			return False
		
		# Cruce alcista EMA20 > EMA50 confirmado
		cruce_ema = df["EMA_20"].iloc[-3] < df["EMA_50"].iloc[-3] and df["EMA_20"].iloc[-2] > df["EMA_50"].iloc[-2]

		# Cierre actual rompe resistencia de 20 velas
		close = df["close"].iloc[-2]
		resistencia = df["high"].rolling(20).max().iloc[-3]
		rompe_resistencia = close > resistencia * 1.01

		# Volumen alto vs promedio
		vol = df["volume"].iloc[-2]
		vol_prom = df["volume"].rolling(20).mean().iloc[-2]
		volumen_alto = vol > vol_prom * 1.5

		# RSI cruzando 60 hacia arriba
		rsi = df["RSI"].iloc[-2]
		rsi_prev = df["RSI"].iloc[-3]
		rsi_cruza_60 = rsi_prev < 60 and rsi > 60

		# Bollinger comprimido y rompimiento por arriba
		bb_upper = df["BB_upper"].iloc[-2]
		bb_lower = df["BB_lower"].iloc[-2]
		ancho_bb = (bb_upper - bb_lower) / df["close"].iloc[-2]
		bollinger_comprimido = ancho_bb < 0.04
		rompe_bb = close > bb_upper

		return all([cruce_ema, rompe_resistencia, volumen_alto, rsi_cruza_60, bollinger_comprimido, rompe_bb])
	except Exception as e:
		print(f"⚠️ Error en detectar_setup_explosivo_alcista: {e}")
		return False

def detectar_setup_dump_bajista(df, tipo_señal):
	try:
		if df is None or len(df) < 50:
			return False
		
		if tipo_señal != "SHORT":
			return False
		
		# Cruce bajista EMA20 < EMA50 confirmado
		cruce_ema = df["EMA_20"].iloc[-3] > df["EMA_50"].iloc[-3] and df["EMA_20"].iloc[-2] < df["EMA_50"].iloc[-2]

		# Cierre rompe soporte reciente
		close = df["close"].iloc[-2]
		soporte = df["low"].rolling(20).min().iloc[-3]
		rompe_soporte = close < soporte * 0.99

		# RSI sobrecomprado que comienza a caer
		rsi = df["RSI"].iloc[-2]
		rsi_prev = df["RSI"].iloc[-3]
		rsi_reversa = rsi < rsi_prev and rsi > 70

		# Vela de reversión bajista (cuerpo rojo dominante)
		open_ = df["open"].iloc[-2]
		cuerpo = abs(close - open_)
		total = df["high"].iloc[-2] - df["low"].iloc[-2]
		vela_fuerte_bajista = close < open_ and cuerpo / total > 0.6

		# Volumen decreciente en 3 velas anteriores
		volumen_ok = (
			df["volume"].iloc[-4] > df["volume"].iloc[-3] > df["volume"].iloc[-2]
		)

		return all([cruce_ema, rompe_soporte, rsi_reversa, vela_fuerte_bajista, volumen_ok])
	except Exception as e:
		print(f"⚠️ Error en detectar_setup_dump_bajista: {e}")
		return False

def safe_eval(func, *args, default=0):
	try:
		return func(*args)
	except Exception as e:
		print(f"⚠️ Error en {func.__name__}: {e}")
		return default

def calcular_score_tecnico_por_capas(df, tipo_señal, df_1h=None, df_4h=None, par="N/A", grupo="core"):
	"""
	Devuelve un dict con capas: base, confirmacion, riesgo, score_final.
	Objetivo: capturar tendencia líder sin que penalizaciones "maten" el setup.
	"""

	# Guardas
	if df is None or len(df) < 3:
		return {
			"par": par, "tipo_señal": tipo_señal, "grupo": grupo,
			"rsi": 0.0, "adx": 0.0,
			"base": 0.0, "confirmacion": 0.0, "riesgo": 0.0,
			"alpha_riesgo": 1.0, "score_final": 0.0
		}

	layers_cfg = PARAMETROS.get("score_layers", {})
	pesos = layers_cfg.get("pesos", {"base": 1.0, "confirmacion": 0.8, "riesgo": 1.0})
	alpha = layers_cfg.get("alpha_riesgo", {}).get(grupo, 0.75)

	ultima = df.iloc[-2]
	adx = float(ultima.get("ADX", 0) or 0)
	rsi = float(ultima.get("RSI", 0) or 0)

	base = 0.0
	confirm = 0.0
	riesgo = 0.0

	def sumar(lista):
		total = 0.0
		for item in lista:
			func, args = item
			val = safe_eval(func, *args)
			if val is None:
				val = 0.0
			total += float(val)
		return total

	# =========================
	# 1) BASE (tendencia / momentum)  -> SIN multiframe acá
	# =========================
	base_items = [
		(evaluar_tendencia, (df, tipo_señal)),        # incluye EMA20/50 + MACD (según tu implementación)
		(evaluar_adx, (df,)),
		(evaluar_ema_crossover, (df, tipo_señal)),
		# OJO: NO sumar evaluar_macd acá porque ya lo estás sumando dentro de evaluar_tendencia()
	]

	# setups “explosivos” como parte de base
	if safe_eval(detectar_setup_explosivo_alcista, df, tipo_señal, default=False):
		base += 10.0
	if safe_eval(detectar_setup_dump_bajista, df, tipo_señal, default=False):
		base += 10.0

	base += sumar(base_items)

	# =========================
	# 2) CONFIRM (calidad de entrada / alineación)
	# =========================
	confirm_items = [
		# Alineación multiframe (esto va acá, no en base)
		(evaluar_confirmacion_multiframe, (df_1h, df_4h, tipo_señal)),

		(evaluar_volumen, (df,tipo_señal)),
		(evaluar_early_signals, (df,)),
		(evaluar_velas_complejas, (df, tipo_señal)),
		(evaluar_heikin_ashi, (df, tipo_señal)),
		(evaluar_bollinger, (df, tipo_señal)),
		(evaluar_rebotes, (df, tipo_señal)),

		# Estructura / S&R
		(bonificar_estructura_higher_low, (df, tipo_señal)),
		(evaluar_zona_soporte_resistencia, (df, tipo_señal)),
		(bonificar_rebote_en_soporte, (df, tipo_señal)),
		(bonificar_rebote_sobre_zona_ema, (df, tipo_señal)),
		(bonificar_soporte_ascendente, (df, tipo_señal)),

		# Breakouts / rupturas
		(bonificacion_rompimiento_resistencia, (df, tipo_señal)),
		(bonificacion_vela_alcista_fuerte, (df, tipo_señal)),
		(bonificar_rompimiento_consolidacion, (df, tipo_señal)),
		(bonificar_breakout_con_acumulacion_prev, (df, tipo_señal)),
		(bonificar_rompimiento_con_cierre_fuera_del_rango, (df, tipo_señal)),
		(bonificar_pullback_consolida_y_rompe, (df, tipo_señal)),
		(bonificar_ruptura_con_volumen_y_cierre_fuerte, (df, tipo_señal)),
		(bonificar_confluencia, (df, tipo_señal)),

		# “bonus” extra
		(detectar_rebote_agresivo, (df,)),
		(bonificar_conviccion_alta, (df, tipo_señal)),
		(bonificar_reversion_en_zona_neutra, (df, tipo_señal)),
		(evaluar_bonus_rsi_cruce_50, (df, tipo_señal)),
		(evaluar_bonus_martillo, (df, tipo_señal)),
	]

	# Si no hay df_1h/df_4h, evitamos sumar “por error silencioso”
	if df_1h is None or df_4h is None:
		confirm_items = [x for x in confirm_items if x[0] != evaluar_confirmacion_multiframe]

	confirm += sumar(confirm_items)

	# =========================
	# 3) RIESGO (penalizaciones, costo positivo)
	# =========================
	riesgo_items = [
		# micro / timing
		(penalizar_fakeout, (df, tipo_señal)),
		(penalizar_agotamiento_estructura, (df, tipo_señal)),
		(penalizar_volumen_contextual, (df, tipo_señal)),
		(penalizar_distancia_ema21, (df, tipo_señal)),
		(penalizar_long_post_spike_rechazo, (df, tipo_señal)),
		(penalizar_incongruencia, (df, tipo_señal)),
		(penalizar_senal_sin_volumen_confirmacion, (df,)),
		(penalizar_senal_post_explosion_volatilidad, (df,)),
		(penalizar_entrada_en_zona_sin_rango, (df,)),
		(penalizar_rango_previo_bajo, (df,)),
		(penalizar_volatilidad_disparada, (df,)),
		(penalizar_baja_volatilidad, (df,)),
		(penalizar_micro_rango, (df, tipo_señal)),
		(penalizar_adx_decreciente, (df,)),
		(penalizar_atr_decreciente, (df,)),
		(penalizar_senal_con_volatilidad_irregular, (df,)),

		# contradicciones / trampas
		(penalizar_señal_contradicciones, (df, tipo_señal)),
		(penalizar_ruptura_con_rechazo_visible, (df, tipo_señal)),
		(penalizar_falsa_ruptura_con_mecha, (df, tipo_señal)),
		(penalizar_falsa_continuacion, (df, tipo_señal)),
		(evaluar_fomo, (df, tipo_señal)),
		(evaluar_consolidacion, (df, tipo_señal)),
		(penalizar_estructura_incompleta, (df, tipo_señal)),
		(penalizar_entrada_post_rebote_fuerte_contra_tendencia, (df, tipo_señal)),

		# penalizaciones “short contra estructura”
		(penalizar_long_con_rsi_en_sobrecompra, (df, tipo_señal)),
		(penalizacion_cruce_ema_alcista, (df, tipo_señal)),
		(penalizacion_volumen_fuerte_vela_alcista, (df, tipo_señal)),
		(penalizacion_estructura_alcista, (df, tipo_señal)),
		(penalizar_short_sobreventa_extrema, (df, tipo_señal)),
		(penalizar_short_adx_extremo, (df, tipo_señal)),
		(penalizar_short_sobre_soporte_activo, (df, tipo_señal)),
		(penalizar_short_sin_rechazo_claro, (df, tipo_señal)),
		(penalizar_short_con_rebote_post_spike, (df, tipo_señal)),
		(penalizar_short_en_estructura_alcista, (df, tipo_señal)),
		(penalizar_rompimiento_resistencia, (df, tipo_señal)),
		(penalizar_divergencia_positiva, (df, tipo_señal)),
		(penalizar_rsi_rebote, (df, tipo_señal)),
		(penalizar_sombra_inferior_larga, (df, tipo_señal)),
		(evaluar_reversion, (df, tipo_señal)),
		(penalizar_divergencia_oculta, (df, tipo_señal)),
	]

	# Macro penalties (solo si hay data)
	if df_1h is not None and df_4h is not None:
		riesgo_items += [
			(penalizar_tendencia_contraria_en_macro, (df_1h, df_4h, tipo_señal)),
			(penalizar_long_con_bajada_en_1h, (df_1h, tipo_señal)),
			(penalizar_multiframe_estructura_alcista, (df_1h, df_4h, tipo_señal)),
		]

	riesgo += sumar(riesgo_items)

	# --- Regla "trend leader": RSI alto NO castiga si ADX fuerte ---
	rsi_umbral = layers_cfg.get("rsi_sobrecompra_umbral", 70)
	adx_perdon = layers_cfg.get("rsi_sobrecompra_perdon_si_adx_ge", 30)
	factor_rsi = layers_cfg.get("rsi_sobrecompra_factor_riesgo", 0.35)

	if tipo_señal == "LONG" and rsi >= rsi_umbral and adx >= adx_perdon:
		riesgo *= float(factor_rsi)

	# =========================
	# Score final
	# =========================
	score_bruto = (base * pesos["base"]) + (confirm * pesos["confirmacion"]) - (riesgo * pesos["riesgo"] * alpha)
	score_final = max(0.0, min(100.0, float(score_bruto)))
 
	if PARAMETROS.get("debug_score", False):
		print(
			f"📊 {par} {tipo_señal} | "
			f"BASE={base:.2f} "
			f"CONF={confirm:.2f} "
			f"RIESGO={riesgo:.2f} "
			f"(α={alpha}) "
			f"RSI={rsi:.1f} ADX={adx:.1f}"
		)

	return {
		"par": par,
		"tipo_señal": tipo_señal,
		"grupo": grupo,
		"rsi": rsi,
		"adx": adx,
		"base": round(float(base), 3),
		"confirmacion": round(float(confirm), 3),
		"riesgo": round(float(riesgo), 3),
		"alpha_riesgo": float(alpha),
		"score_final": round(float(score_final), 3),
	}

def calcular_score_tecnico(df, tipo_señal, df_1h=None, df_4h=None, par="N/A"):
	"""
	Score técnico SOLO por capas (base + confirmación - riesgo * alpha_riesgo).

	- Devuelve siempre float (nunca None)
	- Usa grupo core/satelite para alpha_riesgo
	- Imprime debug opcional si PARAMETROS["debug_score"] = True
	"""
	# Seguridad: nunca devolvemos None
	if df is None or len(df) < 3:
		return 0.0

	# Determinar grupo
	grupo = "core" if par in PARES.get("core", []) else "satelite"

	# Calcular por capas (tu función existente)
	out = calcular_score_tecnico_por_capas(
		df=df,
		tipo_señal=tipo_señal,
		df_1h=df_1h,
		df_4h=df_4h,
		par=par,
		grupo=grupo
	)

	# A prueba de fallos
	if not isinstance(out, dict):
		return 0.0

	score = out.get("score_final", 0.0)

	# Normalizar a float y proteger NaN/None
	try:
		score = float(score)
	except Exception:
		score = 0.0

	# Debug opcional
	if PARAMETROS.get("debug_score", False):
		base = out.get("base", 0.0)
		conf = out.get("confirmacion", 0.0)
		ries = out.get("riesgo", 0.0)
		alpha = out.get("alpha_riesgo", 0.0)
		print(
			f"🧮 SCORE {par} ({grupo}) {tipo_señal} | "
			f"base={base:.1f} conf={conf:.1f} riesgo={ries:.1f} alpha={alpha:.2f} => final={score:.1f}"
		)

	return score