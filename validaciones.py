import pandas as pd
from data_manager import obtener_ohlcv
from indicadores import agregar_indicadores, calcular_score_tecnico, cargar_datos_multiframe
from binance_client import exchange, determinar_porcentaje_inversion
from config import PARAMETROS, PARAMETROS_DINAMICOS_ACTUALES
from logs import guardar_log_descartes, guardar_log_senal_valida

def validar_breakout_confirmado(df, margen_pct=0.005):
	"""
	Evalúa si el precio rompió una resistencia reciente con volumen y cierre por encima.
	"""
	try:
		resistencias = df["high"].rolling(20).max()
		resistencia = resistencias.iloc[-2]  # última resistencia reciente
		close = df["close"].iloc[-2]
		open_ = df["open"].iloc[-2]
		volumen_actual = df["volume"].iloc[-2]
		volumen_prom = df["volume"].rolling(20).mean().iloc[-2]

		# Cierre por encima + vela sólida + volumen fuerte
		ruptura = close > resistencia * (1 + margen_pct)
		vela_fuerte = (close > open_) and ((close - open_) / (df["high"].iloc[-2] - df["low"].iloc[-2]) > 0.6)
		volumen_ok = volumen_actual > volumen_prom * 1.3

		if ruptura and vela_fuerte and volumen_ok:
			return True
		else:
			return False

	except Exception as e:
		print(f"⚠️ Error en validar_breakout_confirmado: {e}")
		return False

def confirmar_multitimeframe_dinamico(par, tipo_señal):
	regimen = PARAMETROS.get("regimen_mercado", "transicional")

	if regimen == 'lateral':
		frames = ['15m']
	elif regimen == 'transicional':
		frames = ['1h']
	else:
		frames = ['1h', '4h']

	def validar(df):
		try:
			if df is None or df.empty or len(df) < 20:
				return False
			columnas = ['EMA_9', 'EMA_21', 'EMA_20', 'EMA_50', 'ADX']
			if not all(col in df.columns for col in columnas):
				print(f"⚠️ Faltan columnas en DataFrame: {df.columns.tolist()}")
				return False

			if tipo_señal == 'LONG':
				return (
					df['EMA_9'].iloc[-2] > df['EMA_21'].iloc[-2] and
					df['EMA_20'].iloc[-2] > df['EMA_50'].iloc[-2] and
					df['ADX'].iloc[-2] > 20
				)
			else:
				return (
					df['EMA_9'].iloc[-2] < df['EMA_21'].iloc[-2] and
					df['EMA_20'].iloc[-2] < df['EMA_50'].iloc[-2] and
					df['ADX'].iloc[-2] > 20
				)
		except Exception as e:
			print(f"⚠️ Error en validar multiframe: {e}")
			return False

	try:
		resultados = []
		for tf in frames:
			try:
				raw = obtener_ohlcv(exchange, par, timeframe=tf)
				if not raw or len(raw) == 0:
					print(f"⚠️ OHLCV vacío para {par} [{tf}]")
					return False

				df = pd.DataFrame(raw, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
				df = agregar_indicadores(df)
				resultados.append(validar(df))
			except Exception as e:
				print(f"⚠️ Error cargando o procesando datos para {par} [{tf}]: {e}")
				return False

		return all(resultados)

	except Exception as e:
		print(f"⚠️ Error general en multiframe dinámico para {par}: {e}")
		return False


	
def es_señal_tardia(df, tipo):
	rsi = df["RSI"].iloc[-2]
	close = df["close"].iloc[-2]
	ema20 = df["EMA_20"].iloc[-2]
	atr = df["ATR"].iloc[-2]
	
	if tipo == "LONG":
		if rsi > 75 or close > ema20 + 2 * atr:
			return True
	if tipo == "SHORT":
		if rsi < 25 or close < ema20 - 2 * atr:
			return True
	return False

def determinar_tipo_entrada(spread_pct, roi_tp, parametros):
	"""
	Determina si se debe usar orden MARKET o LIMIT según el spread y el ROI.
	"""
	if spread_pct <= parametros["spread_maximo"]:
		return "MARKET"
	elif spread_pct <= 0.15 and roi_tp >= 5:
		return "MARKET"
	else:
		return "LIMIT"

def evaluar_tipo_entrada(df, tipo, par, saldo_falso_usdt):
	"""
	Evalúa si hay una entrada válida para el tipo (LONG o SHORT).
	Retorna la señal si cumple condiciones, o None si no aplica.
	"""
	
	# VELA DÉBIL
	close = df["close"].iloc[-2]
	open_ = df["open"].iloc[-2]
	high = df["high"].iloc[-2]
	low = df["low"].iloc[-2]
	cuerpo = abs(close - open_)
	mecha_superior = high - max(close, open_)
	ultima = df.iloc[-2]
	rsi_cae = ultima['RSI'] < df['RSI'].iloc[-3]
	señal_temprana = df['early_signal_score'].iloc[-2]

	if tipo == "LONG" and close < open_ and mecha_superior > cuerpo * 1.5:
		print(f"⚠️ Vela débil para LONG en {par}.")
		return None

	# RSI BAJO
	rsi = df["RSI"].iloc[-2]
	if tipo == "LONG" and rsi < 40 and rsi_cae:
		print(f"⚠️ RSI demasiado bajo ({rsi:.2f}) para LONG en {par}")
		return None

	if tipo == "LONG" and df["ADX"].iloc[-2] < 15:
		print(f"⚠️ ADX bajo en {par} → posible mercado lateral.")
		return None


	# ✅ Confirmaciones individuales
	ema_confirm = (
		df["EMA_20"].iloc[-2] > df["EMA_50"].iloc[-2]
		if tipo == "LONG"
		else df["EMA_20"].iloc[-2] < df["EMA_50"].iloc[-2]
	)
	rsi_confirm = (
		df["RSI"].iloc[-2] > 50
		if tipo == "LONG"
		else df["RSI"].iloc[-2] < 50
	)
	macd_confirm = (
		df["MACD"].iloc[-2] > df["MACD_signal"].iloc[-2]
		if tipo == "LONG"
		else df["MACD"].iloc[-2] < df["MACD_signal"].iloc[-2]
	)
	
	confirmaciones = sum([ema_confirm, rsi_confirm, macd_confirm])

	if confirmaciones < 2:
		print(f"{par} - ❌ Confirmaciones técnicas insuficientes ({confirmaciones}/3)")
		return None

	# ✅ Precios y cálculo de TP/SL
	price = df["close"].iloc[-2]
	atr = df["ATR"].iloc[-2]
 
	df_multiframe = cargar_datos_multiframe(par)
	df_1h = df_multiframe.get("1h")
	df_4h = df_multiframe.get("4h")

	tp = price + (atr * 3) if tipo == "LONG" else price - (atr * 3)
	sl = price - (atr * 1) if tipo == "LONG" else price + (atr * 1)

	roi_tp = abs((tp - price) / price) * 100
	roi_sl = abs((sl - price) / price) * 100

	score = calcular_score_tecnico(df, tipo, df_1h, df_4h, par)
	
	if señal_temprana >= 5 and roi_tp >= 2:
		print(f"⚡ Señal temprana detectada en {par}, permitiendo entrada marginal.")
	
	print(f"🧮 Evaluando señal en {par} - Tipo: {tipo}")
	print(f"Score técnico: {score} / Mínimo requerido: {PARAMETROS['score_minimo']}")
	print(f"ROI estimado: {roi_tp:.2f}%")

	# ❌ Descarta señales con RSI contrario extremo
	if tipo == "LONG" and df["RSI"].iloc[-2] > 80:
		print(f"{par} - ❌ RSI demasiado alto para LONG (>80), posible sobrecompra.")
		return None
	if tipo == "SHORT" and df["RSI"].iloc[-2] < 20:
		print(f"{par} - ❌ RSI demasiado bajo para SHORT (<20), posible sobreventa.")
		return None

	# ✅ Clasificación de señal
	if roi_tp >= PARAMETROS["roi_ultra"] and score >= PARAMETROS["score_ultra"]:
		tipo_texto = "ULTRA PREMIUM"
		icono = "💎"
		prioridad = 1
	elif roi_tp >= PARAMETROS["roi_premium"] and score >= PARAMETROS["score_premium"]:
		tipo_texto = "PREMIUM"
		icono = "✨"
		prioridad = 2
	elif roi_tp >= PARAMETROS["roi_bajo"] and score >= PARAMETROS["score_minimo"]:
		tipo_texto = "BÁSICA"
		icono = "🔹"
		prioridad = 3
	elif señal_temprana >= 5 and (roi_tp >= 2 or score >= 60):
		print(f"⚡ Señal temprana fuerte detectada en {par}, entrada validada con score/ROI marginal.")
		tipo_texto = "SEÑAL TEMPRANA"
		icono = "🚀"
		prioridad = 4 
	else:
		print(f"{par} - ❌ Señal descartada por ROI/Score insuficientes (ROI={roi_tp:.2f}%, Score={score})")
		guardar_log_descartes(par, roi_tp, score, df['ADX'].iloc[-2], df["ATR"].iloc[-2], "ROI/Score insuficientes en evaluar_tipo_entrada()")
		return None

	# ✅ Validación mínima de ROI
	if roi_tp < PARAMETROS["roi_bajo"]:
		print(f"❌ Señal descartada por ROI bajo ({roi_tp:.2f}% < {PARAMETROS['roi_bajo']}%)")
		return None

	# ✅ Validación de volumen
	vol_actual = df["volume"].iloc[-2]
	vol_promedio = df["volume"].rolling(20).mean().iloc[-2]
	if vol_actual < vol_promedio * PARAMETROS["factor_volumen_minimo"]:
		print(f"{par} - ❌ Volumen actual ({vol_actual:.2f}) inferior al 80% del promedio ({vol_promedio:.2f})")
		return None

	# ✅ Validación de spread
	spread = df["high"].iloc[-2] - df["low"].iloc[-2]
	if spread > price * PARAMETROS["factor_spread_maximo"]:
		print(f"{par} - ❌ Spread alto ({spread:.6f}) supera el {PARAMETROS['factor_spread_maximo']*100:.1f}% del precio ({price:.6f})")
		return None

	spread_pct = spread / price * 100
	tipo_orden = determinar_tipo_entrada(spread_pct, roi_tp, PARAMETROS)

	# ✅ Confirmación multiframe
	if not confirmar_multitimeframe_dinamico(par, tipo):
		return None

	# ✅ Calcular monto en USDT según porcentaje recomendado
	porcentaje_inversion = determinar_porcentaje_inversion()
	monto_usdt = round(saldo_falso_usdt * porcentaje_inversion, 2)
	
	grupo = 'CORE' if par in PARAMETROS["pares_core"] else 'SATÉLITE'

	# ✅ Registro en log
	guardar_log_senal_valida({
		"par": par,
		"tipo": tipo,
		"entrada": price,
		"tp": tp,
		"sl": sl,
		"roi_tp": roi_tp,
		"roi_sl": roi_sl,
		"score": score,
		"prioridad": prioridad,
		"clasificacion": tipo_texto,
		"tipo_orden": tipo_orden,
		"monto_usdt": monto_usdt,
		"grupo": grupo
	})

	return {
	"par": par,
	"tipo": tipo,
	"entrada": price,
	"tp": tp,
	"sl": sl,
	"roi_tp": roi_tp,
	"roi_sl": roi_sl,
	"score": score,
	"prioridad": prioridad,
	"clasificacion": tipo_texto,
	"icono": icono,
	"tipo_orden": tipo_orden,
	"monto_usdt": monto_usdt,
	"grupo": grupo
}
	
def validar_ema(df, tipo):
	ema9 = df['EMA_9'].iloc[-2]
	ema21 = df['EMA_21'].iloc[-2]
	if tipo == 'LONG':
		return ema9 > ema21
	else:
		return ema9 < ema21

def validar_rsi(df, tipo):
	rsi_actual = df['RSI'].iloc[-2]
	rsi_anterior = df['RSI'].iloc[-3]
	if tipo == 'LONG':
		return rsi_actual > 48 and rsi_anterior <= 48
	else:
		return rsi_actual < 52 and rsi_anterior >= 52

def validar_estructura_vela(df, tipo):
	close = df['close'].iloc[-2]
	open_ = df['open'].iloc[-2]
	high = df['high'].iloc[-2]
	low = df['low'].iloc[-2]
	cuerpo = abs(close - open_)
	vela_total = high - low
	if vela_total == 0:
		return False
	if tipo == 'LONG':
		return (close > high - 0.35 * vela_total) and (cuerpo >= 0.5 * vela_total)
	else:
		return (close < low + 0.35 * vela_total) and (cuerpo >= 0.5 * vela_total)

def evaluar_posicion_abierta(par, df, tipo, precio_entrada, precio_actual, tiempo_abierto_minutos):
	resultado = {"accion": "mantener", "motivo": "", "recomendacion": ""}
	motivos = []

	if df is None or len(df) < 50:
		return {"accion": "cerrar", "motivo": "Datos insuficientes", "recomendacion": ""}

	if 'EMA_20' not in df.columns:
		df = agregar_indicadores(df)

	ultima = df.iloc[-2]
	adx = ultima['ADX']
	rsi = ultima["RSI"]
	
	# ROI actual
	roi_actual = ((precio_actual - precio_entrada) / precio_entrada * 100) if tipo == "LONG" else ((precio_entrada - precio_actual) / precio_entrada * 100)

	# Score técnico actual
	df_multiframe = cargar_datos_multiframe(par)
	df_1h = df_multiframe.get("1h")
	df_4h = df_multiframe.get("4h")
	score_base = calcular_score_tecnico(df, tipo, df_1h, df_4h, par)
	score = score_base
	motivos.append(f"🧠 Score técnico base: {score_base:.1f}")

	# =======================
	# COMPARAR VS. POSICIÓN INICIAL
	# =======================
	df_ini = pd.read_csv("posiciones_iniciales.csv")
	df_ini["symbol"] = df_ini["symbol"].astype(str).str.strip().str.upper()
	fila = df_ini[df_ini["symbol"] == par.upper()]
	if not fila.empty:
		score_inicial = float(fila["score_inicial"].values[0])
		roi_inicial = float(fila["roi_inicial"].values[0])
		adx_inicial = float(fila["adx_inicial"].values[0]) if "adx_inicial" in fila.columns else None

		diferencia_score = score - score_inicial
		diferencia_roi = roi_actual - roi_inicial
		diferencia_adx = adx - adx_inicial if adx_inicial is not None else None

		if diferencia_score > 5:
			score += 10
			motivos.append(f"📈 Score mejoró (+{diferencia_score:.1f}) [+10]")
		elif diferencia_score < -5:
			score -= 12
			motivos.append(f"📉 Score empeoró ({diferencia_score:.1f}) [-12]")

		if diferencia_roi > 1:
			score += 6
			motivos.append(f"📈 ROI mejoró (+{diferencia_roi:.1f}%) [+6]")
		elif diferencia_roi < -1:
			score -= 8
			motivos.append(f"📉 ROI empeoró ({diferencia_roi:.1f}%) [-8]")

		if diferencia_adx is not None:
			if diferencia_adx > 3:
				score += 5
				motivos.append(f"📈 ADX mejoró (+{diferencia_adx:.1f}) [+5]")
			elif diferencia_adx < -3:
				score -= 5
				motivos.append(f"📉 ADX empeoró ({diferencia_adx:.1f}) [-5]")

	# Bono especial por ROI actual fuerte
	if roi_actual > 5:
		score += 10
		motivos.append("💰 ROI > 5% [+10]")
	elif roi_actual > 0:
		score += 3
		motivos.append("💰 ROI positivo [+3]")

	# Evaluación final
	if roi_actual < -5 or (roi_actual < -3 and score <= 10) or (roi_actual < 0 and adx < 15) or (tiempo_abierto_minutos and tiempo_abierto_minutos > 90 and roi_actual < 1):
		resultado["accion"] = "cerrar"
		resultado["motivo"] = f"🔻 Cierre sugerido: ROI={roi_actual:.2f}%, Score={score} → {' | '.join(motivos)}"
	elif score >= 40:
		resultado["accion"] = "reforzar"
		resultado["motivo"] = f"✅ Convicción técnica alta: Score={score} → {' + '.join(motivos)}"
		resultado["recomendacion"] = f"Reforzar si hay capital. ROI actual: {roi_actual:.2f}%"
	else:
		resultado["accion"] = "mantener"
		resultado["motivo"] = f"📊 Condiciones estables: Score={score} → {' + '.join(motivos)}"
		resultado["recomendacion"] = f"ROI actual: {roi_actual:.2f}%"

	resultado["score"] = score
	return resultado