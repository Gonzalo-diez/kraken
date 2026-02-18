import ccxt
import pandas as pd
import time
from config import MODO_EJECUCION, MARGEN_MINIMO_TP
from datetime import datetime
from utils import normalizar_par, registrar_operacion, determinar_apalancamiento, calcular_roi_tp_sl, actualizar_resultado_operacion
from telegram import enviar_mensaje_telegram, enviar_telegram
from logs import guardar_log_descartes, loggear_senal
from ordenes import determinar_tipo_orden
from data_manager import obtener_ordenes_abiertas, obtener_precio_actual, actualizar_posiciones, obtener_ordenes_de_par, obtener_apalancamiento_real, obtener_ticker, establecer_apalancamiento
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("API_KEY")
secret = os.getenv("SECRET")


exchange = ccxt.binance({
	'enableRateLimit': True,
 	'timeout': 30000,
	'options': {
		'defaultType': 'future'
	}
})

try:
	# Creación del objeto binance_auth para la conexión a Binance Futures
	binance_auth = ccxt.binance({
		'apiKey': api_key,
		'secret': secret,
		'enableRateLimit': True,
		'timeout': 30000,	
		'options': {
				'defaultType': 'future',
				'adjustForTimeDifference': True,
				'recvWindow': 60000
            }
	})
	binance_auth.options["warnOnFetchOpenOrdersWithoutSymbol"] = False

except Exception as e:
	print("⚠️ Error al inicializar binance_auth:", e)
	binance_auth = None  # para evitar errores posteriores
	
# Cargar todos los mercados disponibles al inicio
futures_markets = {}
futures_symbols = []

def inicializar_mercados():
    global futures_markets, futures_symbols
    try:
        if binance_auth is None:
            print("⚠️ binance_auth no está inicializado.")
            return {}

        # 1) Sync de reloj (ccxt lo usa internamente si adjustForTimeDifference=True)
        binance_auth.load_time_difference()
        td = getattr(binance_auth, "timeDifference", None)
        print(f"⏱️ timeDifference (ccxt) con Binance: {td} ms")

        # 2) Cargar mercados futures
        futures_markets = binance_auth.load_markets({'type': 'future'})
        futures_symbols = list(futures_markets.keys())
        print(f"✔️ Mercados cargados correctamente ({len(futures_symbols)})")
        return futures_markets

    except Exception as e:
        print(f"❌ Error cargando mercados: {e}")
        return {}


def determinar_porcentaje_inversion():
	return 0.05

def obtener_saldo_binance():
	balance = binance_auth.fetch_balance({'type': 'future'})
	return balance['total']['USDT']

def ejecutar_orden_market(par, tipo, atr, monto_usdt, entrada, price=None, tipo_orden=None, tp=None, sl=None, score=None, roi_tp=None, roi_sl=None, grupo="CORE"):
	if MODO_EJECUCION == "sim":
		print(f"🧪 [SIM] ejecutar_orden_market llamado para {par}, pero MODO_EJECUCION='sim'. No se envía orden a Binance.")
		# Podés devolver algo “fake” que no active guardar_posicion_abierta:
		return {"status": "simulado", "precio_real": entrada, "roi_tp_real": roi_tp, "roi_sl_real": roi_sl}

	symbol = normalizar_par(par)
	side = "buy" if tipo == "LONG" else "sell"
	side_opuesta = "sell" if tipo == "LONG" else "buy"
	ticker_actual = obtener_ticker(exchange, symbol)

	def existe_en_futures(symbol):
		return any(symbol in s.replace("/", "").replace(":", "") for s in futures_symbols)

	if not existe_en_futures(symbol):
		print(f"⚠️ El par {symbol} no está disponible en Binance Futures.")

		guardar_log_descartes(
			par,
			float(roi_tp) if roi_tp is not None else 0.0,
			float(score) if score is not None else 0.0,
			0.0,  # no tenés ADX en esta capa
			float(atr) if atr is not None else 0.0,
			"par_no_disponible_futures",
			tipo=tipo,             # "LONG" / "SHORT"
			grupo=grupo,           # CORE / SATÉLITE
			etapa="ejecucion_market",
			ml_prob=None,
			extra={
				"symbol": symbol,
				"monto_usdt": float(monto_usdt) if monto_usdt is not None else None,
			},
		)

		return "descartada"


	try:
		market = binance_auth.market(symbol)
		if not market.get('active', True):
			print(f"❌ El mercado {symbol} no está activo.")

			guardar_log_descartes(
				par,
				float(roi_tp) if roi_tp is not None else 0.0,
				float(score) if score is not None else 0.0,
				0.0,  # no tenés ADX en esta capa
				float(atr) if atr is not None else 0.0,
				"mercado_no_activo",
				tipo=tipo,             # "LONG" / "SHORT"
				grupo=grupo,           # CORE / SATÉLITE
				etapa="ejecucion_market",
				ml_prob=None,
				extra={
					"symbol": symbol,
					"market_active_flag": bool(market.get("active", False)),
					"market_status": market.get("status"),
					# si querés algo más de contexto sin explotar el CSV:
					"market_type": market.get("type"),
					"contract_size": market.get("contractSize"),
				},
			)

			return "descartada"

		if not price:
			price = obtener_precio_actual(exchange, symbol)
			if price is None:
				print(f"⚠️ No se pudo obtener el precio actual para {par} ({symbol}).")

				guardar_log_descartes(
					par,
					float(roi_tp) if roi_tp is not None else 0.0,
					float(score) if score is not None else 0.0,
					0.0,  # no tenés ADX en esta capa
					float(atr) if atr is not None else 0.0,
					"no_se_pudo_obtener_precio",
					tipo=tipo,           # "LONG" / "SHORT"
					grupo=grupo,         # CORE / SATÉLITE
					etapa="ejecucion_market",
					ml_prob=None,
					extra={
						"symbol": symbol,
						"monto_usdt": float(monto_usdt) if "monto_usdt" in locals() and monto_usdt is not None else None,
						"wallet_balance": float(wallet_balance) if "wallet_balance" in locals() and wallet_balance is not None else None,
					},
				)

				return "descartada"

		# 🚫 Validación adicional para evitar precios inválidos
		if price <= 0:
			print(f"❌ Precio inválido en ejecutar_orden_market para {par}: {price}")
			guardar_log_descartes(
				par,
				float(roi_tp) if roi_tp is not None else 0.0,
				float(score) if score is not None else 0.0,
				0.0,                                    # no hay ADX acá
				float(atr) if atr is not None else 0.0,
				"price_cero_o_negativo",
				tipo=tipo,
				grupo=grupo,
				etapa="ejecucion_market",
				ml_prob=None,
				extra={
					"price": float(price),
					"entrada": float(entrada) if entrada is not None else None,
				},
			)
			return "descartada"

		apalancamiento = determinar_apalancamiento(score, tipo, atr) if score is not None else 5
		roi_maximo_neto = 20.0

		if tp and entrada and score:
			roi_tp, roi_sl = calcular_roi_tp_sl(tipo, entrada, tp, sl, apalancamiento)

			# Ajuste de TP si excede el ROI máximo
			if tipo == "LONG":
				tp_max = entrada * (1 + roi_maximo_neto / (100 * apalancamiento))
				if tp > tp_max:
					print(f"⚠️ TP recortado de {tp:.6f} a {tp_max:.6f} por ROI > {roi_maximo_neto}%")
					tp = round(tp_max, 6)
			elif tipo == "SHORT":
				tp_min = entrada * (1 - roi_maximo_neto / (100 * apalancamiento))
				if tp < tp_min:
					print(f"⚠️ TP recortado de {tp:.6f} a {tp_min:.6f} por ROI > {roi_maximo_neto}%")
					tp = round(tp_min, 6)

			porcentaje_wallet = determinar_porcentaje_inversion()
		else:
			porcentaje_wallet = 0.05  # Por seguridad

		wallet_balance = obtener_saldo_binance()
		monto_margen = max(wallet_balance * porcentaje_wallet, 5.3 / apalancamiento)
		tamaño_posicion = monto_margen * apalancamiento
		cantidad = tamaño_posicion / price

		precision = int(market.get("precision", {}).get("amount", 4))
		cantidad = round(cantidad, precision)
		notional = cantidad * price
		min_notional = market.get("limits", {}).get("cost", {}).get("min", 5.01)
		min_qty = market.get("limits", {}).get("amount", {}).get("min", 0.0)
		
		if notional < min_notional:
			print(f"❌ Orden rechazada por notional insuficiente:")
			print(f"   🔸 Par: {symbol}")
			print(f"   🔸 Cantidad redondeada: {cantidad}")
			print(f"   🔸 Precio: {price}")
			print(f"   🔸 Notional final: {notional:.4f} USDT")
			print(f"   🔸 Mínimo requerido: {min_notional:.2f} USDT")
			guardar_log_descartes(
				par,
				float(roi_tp) if roi_tp is not None else 0.0,
				float(score) if score is not None else 0.0,
				0.0,
				float(atr) if atr is not None else 0.0,
				"notional_menor",
				tipo=tipo,
				grupo=grupo,
				etapa="ejecucion_market",
				ml_prob=None,
				extra={
					"cantidad": float(cantidad),
					"price": float(price),
					"notional": float(notional),
					"min_notional": float(min_notional),
					"wallet_balance": float(wallet_balance),
					"apalancamiento": float(apalancamiento),
				},
			)
			return "descartada"
		
		if cantidad < min_qty or cantidad <= 0:
			print(f"⚠️ Cantidad {cantidad} inválida para {symbol}")

			guardar_log_descartes(
				par,
				float(roi_tp) if roi_tp is not None else 0.0,
				float(score) if score is not None else 0.0,
				0.0,  # no tenés ADX acá
				float(atr) if atr is not None else 0.0,
				"cantidad_invalida_ejecucion",
				tipo=tipo,           # "LONG"/"SHORT"
				grupo=grupo,         # CORE/SATÉLITE
				etapa="ejecucion_market",
				ml_prob=None,
				extra={
					"cantidad": float(cantidad),
					"min_qty": float(min_qty),
					"symbol": symbol,
					"price": float(price) if "price" in locals() and price is not None else None,
					"notional": float(cantidad * price) if "price" in locals() and price is not None else None,
					"wallet_balance": float(wallet_balance) if "wallet_balance" in locals() and wallet_balance is not None else None,
				},
			)
			return "descartada"

		if tipo_orden is None:
			ask = ticker_actual.get('ask', price * 1.001)
			bid = ticker_actual.get('bid', price * 0.999)
			spread_pct = (ask - bid) / price * 100
			tipo_orden = determinar_tipo_orden(spread_pct, roi_tp)

		order_params = {
			"symbol": symbol,
			"side": side,
			"type": tipo_orden,
			"amount": float(cantidad),
			"params": {
				"positionSide": "LONG" if tipo == "LONG" else "SHORT"
			}
		}

		if tipo_orden == "LIMIT":
			order_params["price"] = round(entrada, 5)
			order_params["params"]["timeInForce"] = "GTC"
			
		if tipo_orden == "MARKET":
			# TP mínimo por MARGEN_MINIMO_TP
			if tp:
				if (tipo == "LONG"  and tp <= price * (1 + MARGEN_MINIMO_TP)) or \
				(tipo == "SHORT" and tp >= price * (1 - MARGEN_MINIMO_TP)):
					print("❌ TP inválido con precio estimado. No envío la orden base.")
					guardar_log_descartes(
						par,
						float(roi_tp) if roi_tp is not None else 0.0,
						float(score) if score is not None else 0.0,
						0.0,
						float(atr) if atr is not None else 0.0,
						"tp_demasiado_cercano_pre",
						tipo=tipo,
						grupo=grupo,
						etapa="ejecucion_market",
						ml_prob=None,
						extra={
							"price_estimado": float(price),
							"tp": float(tp),
							"sl": float(sl) if sl is not None else None,
							"margen_minimo_tp_cfg": float(MARGEN_MINIMO_TP),
						},
					)
					return "descartada"
			# SL mínimo ~0.5% desde el precio estimado
			margen_min_sl = price * 0.005
			if (tipo == "LONG"  and (not sl or sl >= price or (price - sl) < margen_min_sl)) or \
			(tipo == "SHORT" and (not sl or sl <= price or (sl - price) < margen_min_sl)):
				print("❌ SL inválido con precio estimado. No envío la orden base.")
				guardar_log_descartes(
					par,
					float(roi_tp) if roi_tp is not None else 0.0,
					float(score) if score is not None else 0.0,
					0.0,
					float(atr) if atr is not None else 0.0,
					"sl_demasiado_cercano_pre",
					tipo=tipo,
					grupo=grupo,
					etapa="ejecucion_market",
					ml_prob=None,
					extra={
						"price_estimado": float(price),
						"tp": float(tp) if tp is not None else None,
						"sl": float(sl) if sl is not None else None,
						"margen_min_sl": float(margen_min_sl),
					},
				)
				return "descartada"


		establecer_apalancamiento(binance_auth, symbol, apalancamiento)

		print(f"🛒 Ejecutando orden {tipo_orden} {side} {symbol} {cantidad} contratos a {price}")
		try:
			entrada_orden = binance_auth.create_order(**order_params)
			
			def esperar_fill(order, symbol, timeout_s=8, sleep_s=0.5):
				import time
				inicio = time.time()
				oid = order.get('id') or order.get('info', {}).get('orderId')
				while time.time() - inicio < timeout_s:
					try:
						od = binance_auth.fetch_order(oid, symbol)
						st = (od.get('status') or od.get('info', {}).get('status', '')).lower()
						if st in ('closed','filled'):
							return True
					except Exception:
						pass
					# alternativa robusta: revisar contratos > 0
					pos = actualizar_posiciones(binance_auth, force_refresh=True)
					aliases_obj = _aliases(symbol)
					if any(
						_aliases(p.get("symbol", "")) & aliases_obj
						and float(p.get("contracts", 0) or 0) > 0
						for p in pos
					):
						return True
					time.sleep(sleep_s)
				return False

			filled = esperar_fill(entrada_orden, symbol)
			if not filled:
				try:
					# cancelar la orden base pendiente y salir seguro
					oid = entrada_orden.get('id') or entrada_orden.get('info', {}).get('orderId')
					if oid:
						binance_auth.cancel_order(oid, symbol)
				except Exception as e:
					print(f"⚠️ No se pudo cancelar orden base pendiente: {e}")
				guardar_log_descartes(
					par,
					float(roi_tp) if roi_tp is not None else 0.0,
					float(score) if score is not None else 0.0,
					0.0,
					float(atr) if atr is not None else 0.0,
					"limit_sin_fill",
					tipo=tipo,
					grupo=grupo,
					etapa="ejecucion_market",
					ml_prob=None,
					extra={
						"cantidad": float(cantidad),
						"price": float(price),
						"notional": float(notional),
						"tipo_orden": tipo_orden,
					},
				)
				return "descartada"
			
		except ccxt.BaseError as e:
			mensaje = str(e)
			if "notional" in mensaje:
				print(f"❌ Binance rechazó la orden por notional insuficiente en {symbol}: {mensaje}")
			else:
				print(f"❌ Error inesperado al crear orden en {symbol}: {mensaje}")
			guardar_log_descartes(
				par,
				float(roi_tp) if roi_tp is not None else 0.0,
				float(score) if score is not None else 0.0,
				0.0,
				float(atr) if atr is not None else 0.0,
				"error_ejecucion_binance",
				tipo=tipo,
				grupo=grupo,
				etapa="ejecucion_market",
				ml_prob=None,
				extra={
					"cantidad": float(cantidad),
					"price": float(price),
					"tp": float(tp) if tp is not None else None,
					"sl": float(sl) if sl is not None else None,
					"mensaje": mensaje,
				},
			)
			return "descartada"
		
		precio_real = float(entrada_orden.get('average') or entrada_orden.get('price') or entrada)
		
		if tp:
			if tipo == "LONG":
				tp_max_real = precio_real * (1 + roi_maximo_neto / (100 * apalancamiento))
				if tp > tp_max_real:
					print(f"⚠️ TP recortado nuevamente de {tp:.6f} a {tp_max_real:.6f} tras obtener precio real")
					tp = round(tp_max_real, 6)
			elif tipo == "SHORT":
				tp_min_real = precio_real * (1 - roi_maximo_neto / (100 * apalancamiento))
				if tp < tp_min_real:
					print(f"⚠️ TP recortado nuevamente de {tp:.6f} a {tp_min_real:.6f} tras obtener precio real")
					tp = round(tp_min_real, 6)

		# ROI real
		beneficio = abs(tp - precio_real)
		riesgo = abs(precio_real - sl)
		if tipo == "LONG":
			roi_tp_real =  (tp - precio_real) / precio_real * apalancamiento * 100
			roi_sl_real =  (sl - precio_real) / precio_real * apalancamiento * 100  # debería ser negativo
		else:  # SHORT
			roi_tp_real =  (precio_real - tp) / precio_real * apalancamiento * 100
			roi_sl_real =  (precio_real - sl) / precio_real * apalancamiento * 100

		# Colocar TP y SL si corresponde
		limpiar_ordenes_tp(binance_auth, symbol, tipo=tipo)
		limpiar_ordenes_sl(binance_auth, symbol, tipo=tipo)
		
		print(f"📈 ROI REAL calculado con entrada {precio_real:.6f}: TP={roi_tp_real}%, SL={roi_sl_real}%")

	   # ✅ Ajuste automático al mínimo/máximo permitido con precio_real
		# ✅ Tick real desde filtros de Binance. Evita usar limits.price.min
		filt = None
		try:
			filt = next((f for f in market.get("info", {}).get("filters", [])
						if f.get("filterType") == "PRICE_FILTER" and "tickSize" in f), None)
		except Exception:
			filt = None

		if filt and float(filt.get("tickSize", 0)) > 0:
			tick_size = float(filt["tickSize"])
		else:
			tick_prec = market.get("precision", {}).get("price", 6)
			tick_size = 10 ** (-int(tick_prec))

		# Buffer seguro: 2 ticks, con tope del 1‰ del precio
		buf = max(tick_size * 2, precio_real * 0.0002)
		buf = min(buf, precio_real * 0.001)


		# --- TP: ajustar en vez de anular ---
		if tp:
			if tipo == "LONG":
				tp_min = precio_real * (1 + MARGEN_MINIMO_TP)
				if tp <= tp_min:
					print(f"⚠️ TP muy cercano en LONG. Ajusto a {tp_min:.6f}")
					tp = round(tp_min, 6)
			#else:  # SHORT
				#tp_max = precio_real * (1 - MARGEN_MINIMO_TP)
				#if tp >= tp_max:
					#print(f"⚠️ TP muy cercano en SHORT. Ajusto a {tp_max:.6f}")
					#tp = round(tp_max, 6)

		# --- SL: aplicar distancia mínima (~0.5%) en vez de solo advertir ---
		margen_min_sl = precio_real * 0.005
		if tipo == "LONG":
			sl_req = precio_real - margen_min_sl - buf
			if (not sl) or sl >= sl_req:
				print(f"⚠️ SL inválido/cercano en LONG. Ajusto a {sl_req:.6f}")
				sl = round(sl_req, 6)
		else:  # SHORT
			sl_req = precio_real + precio_real * 0.002
			if (not sl) or sl <= sl_req:
				print(f"⚠️ SL inválido/cercano en SHORT. Ajusto a {sl_req:.6f}")
				sl = round(sl_req, 6)

		tp_colocado = False
		sl_colocado = False

		# 🎯 TP
		if tp and tp > 0:
			print(f"🎯 Creando TP para {symbol} en {tp}")
			try:
				binance_auth.create_order(
					symbol=symbol,
					type="TAKE_PROFIT_MARKET",
					side=side_opuesta,
					amount=None,
					params={
						"stopPrice": round(tp, 6),
						"closePosition": True,
						"clientOrderId": f"TP_{symbol}_{datetime.now().strftime('%H%M%S%f')}",
						"positionSide": "LONG" if tipo == "LONG" else "SHORT",
					},
				)
				tp_colocado = True
			except Exception as e:
				print(f"❌ Error al colocar TP: {e}")

		# 🛡️ SL
		if sl and sl > 0:
			print(f"🛡️ Creando SL para {symbol} en {sl}")
			try:
				binance_auth.create_order(
					symbol=symbol,
					type="STOP_MARKET",
					side=side_opuesta,
					amount=None,
					params={
						"stopPrice": round(sl, 6),
						"closePosition": True,
						"clientOrderId": f"SL_{symbol}_{datetime.now().strftime('%H%M%S%f')}",
						"positionSide": "LONG" if tipo == "LONG" else "SHORT",
					},
				)
				sl_colocado = True
			except Exception as e:
				print(f"❌ Error al colocar SL: {e}")

					
		if not tp_colocado or not sl_colocado:
			# reintento breve para ver si efectivamente quedó una posición abierta
			import time

			aliases_objetivo = _aliases(symbol)
			hay_pos = False
			for _ in range(6):  # ~3s
				pos = actualizar_posiciones(binance_auth, force_refresh=True)
				if any(
					_aliases(p.get("symbol", "")) & aliases_objetivo
					and float(p.get("contracts", 0) or 0) > 0
					for p in pos
				):
					hay_pos = True
					break
				time.sleep(0.5)

			if filled or hay_pos:
				print("🛑 Base llenada sin TP/SL. Cierro forzado.")
				resultado_cierre = forzar_cierre_posicion(par)
				if not resultado_cierre:
					# alerta fuerte para que te enteres si el cierre automático falló
					enviar_mensaje_telegram(
						f"⚠️ ALERTA: no se pudo cerrar forzado {par} tras fallo al crear TP/SL. "
						f"Revisar manualmente la posición en Binance."
					)
			else:
				# si la base nunca se llenó, intentamos cancelar la orden pendiente y listo
				try:
					oid = entrada_orden.get("id") or entrada_orden.get("info", {}).get("orderId")
					if oid:
						binance_auth.cancel_order(oid, symbol)
				except Exception as e:
					print(f"⚠️ No se pudo cancelar orden base pendiente: {e}")

			return "descartada"
			
		if tp is None or sl is None or tp <= 0 or sl <= 0:
			print(f"❌ Error: TP o SL inválido en ejecutar_orden_market → TP={tp}, SL={sl}")

			guardar_log_descartes(
				par,
				float(roi_tp) if roi_tp is not None else 0.0,
				float(score) if score is not None else 0.0,
				0.0,  # no tenés ADX en esta capa
				float(atr) if atr is not None else 0.0,
				"tp_sl_invalidos_ejecucion",
				tipo=tipo,           # "LONG" / "SHORT"
				grupo=grupo,         # CORE / SATÉLITE
				etapa="ejecucion_market",
				ml_prob=None,
				extra={
					"tp": float(tp) if tp is not None else None,
					"sl": float(sl) if sl is not None else None,
					"precio_real": float(precio_real) if "precio_real" in locals() and precio_real is not None else None,
					"entrada": float(entrada) if entrada is not None else None,
				},
			)

			return "descartada"


		roi_tp_adj, roi_sl_adj = calcular_roi_tp_sl(tipo, precio_real, tp, sl, apalancamiento)
		
		loggear_senal(score, roi_tp_adj, roi_sl_adj, par, tipo, grupo)
		enviar_telegram(par, grupo, tipo, entrada, tp, sl, roi_tp_adj, roi_sl_adj, score, monto_usdt, cantidad, tipo_orden, apalancamiento)
		registrar_operacion(par, tipo, entrada, tp, sl, roi_tp_adj, roi_sl_adj, score, apalancamiento, grupo, "PENDIENTE", "PENDIENTE")

		return {
			"status": "ejecutada",
			"precio_real": precio_real,
			"roi_tp_real": roi_tp_real,
			"roi_sl_real": roi_sl_real,
			"tp_efectivo": tp,
			"sl_efectivo": sl
		}

	except Exception as e:
		mensaje = str(e)
		print(f"❌ Error ejecutando orden para {par}: {mensaje}")
		guardar_log_descartes(
			par,
			float(roi_tp) if roi_tp is not None else 0.0,
			float(score) if score is not None else 0.0,
			0.0,
			float(atr) if atr is not None else 0.0,
			"error_ejecucion_market",
			tipo=tipo,
			grupo=grupo,
			etapa="ejecucion_market",
			ml_prob=None,
			extra={"error_msg": mensaje},
		)
		return "descartada"
	
def cerrar_posicion(par, umbral_roi=-5, tiempo_max_min=None):
	if MODO_EJECUCION == "sim":
		print("🧪 [SIM] limpiar_ordenes_residuales no hace nada en modo sim.")
		return
	try:
		posiciones = actualizar_posiciones(binance_auth, force_refresh=True)
		par_normalizado = normalizar_par(par)
		aliases_objetivo = _aliases(par_normalizado)

		# 🔍 Buscar la posición por aliases (GTCUSDT / GTC/USDT / GTC/USDT:USDT)
		posicion = next(
			(
				p
				for p in posiciones
				if _aliases(p.get("symbol", "")) & aliases_objetivo
				and float(p.get("contracts", 0) or 0) > 0
			),
			None,
		)

		if not posicion:
			print(f"⚠️ No hay posición abierta para {par}")
			return None

		# 🔍 Cálculo opcional del tiempo abierto si se solicita
		tiempo_abierto_min = None
		update_time = posicion.get("updateTime")
		if update_time:
			dt_update = datetime.fromtimestamp(int(update_time) / 1000)
			tiempo_abierto_min = (datetime.now() - dt_update).total_seconds() / 60
			print(f"⏱️ Posición en {par} abierta hace {tiempo_abierto_min:.1f} minutos.")

		cantidad = float(posicion.get("contracts", 0) or 0)
		if cantidad <= 0:
			print(f"⚠️ No hay contratos para cerrar en {par}")
			return None

		entrada = float(posicion["entryPrice"])

		# side interno de la posición (BUY/SELL)
		side_raw = str(posicion.get("side", "")).upper()
		tipo = "LONG" if side_raw in ("BUY", "LONG") else "SHORT"

		# Obtener precio actual
		ticker = binance_auth.fetch_ticker(par_normalizado)
		precio_actual = float(ticker["last"])

		# Calcular ROI
		if tipo == "LONG":
			roi = ((precio_actual - entrada) / entrada) * 100
		else:
			roi = ((entrada - precio_actual) / entrada) * 100

		print(f"📉 ROI actual de {par}: {roi:.2f}%")

		# Solo cerrar si el ROI está por debajo del umbral o por tiempo
		cerrar_por_roi = roi < umbral_roi
		cerrar_por_tiempo = (
			tiempo_max_min
			and tiempo_abierto_min
			and tiempo_abierto_min >= tiempo_max_min
			and roi < 1
		)

		if not cerrar_por_roi and not cerrar_por_tiempo:
			print(f"⛔ Posición en {par} no cumple condiciones para cerrar. ROI={roi:.2f}%")
			return None

		# Cancelar órdenes abiertas (TP/SL)
		ordenes = obtener_ordenes_de_par(binance_auth, par_normalizado, force_refresh=True)
		for orden in ordenes:
			try:
				binance_auth.cancel_order(orden["id"], par_normalizado)
				print(f"🧹 Orden cancelada: {orden['id']}")
			except Exception as e:
				print(f"⚠️ No se pudo cancelar orden: {e}")

		# 🔧 Determinar lado de cierre y positionSide correcto (hedge mode)
		if side_raw in ("BUY", "LONG"):
			lado_orden = "sell"
			pos_side = "LONG"
		elif side_raw in ("SELL", "SHORT"):
			lado_orden = "buy"
			pos_side = "SHORT"
		else:
			print(f"⚠️ side desconocido al cerrar {par_normalizado}: {side_raw}")
			# fallback conservador
			lado_orden = "sell" if tipo == "LONG" else "buy"
			pos_side = None

		params = {"positionSide": pos_side} if pos_side else {}

		# Cerrar con orden de mercado
		orden = binance_auth.create_market_order(
			symbol=par_normalizado,
			side=lado_orden,
			amount=cantidad,
			params=params,
		)

		print(f"✅ Posición cerrada para {par} con ROI de {roi:.2f}%")
		return orden

	except Exception as e:
		print(f"⛔ Error al cerrar posición en {par}: {e}")
		return None
	
def _match_side(ps_order, ps_need):
	if not ps_need:            # no se filtró por lado
		return True
	if not ps_order:           # faltante en payload
		return True
	return ps_order in (ps_need, "BOTH")
	
def limpiar_ordenes_tp_sl_duplicadas(binance_auth, symbol):
	"""
	Elimina todas las órdenes TP y SL abiertas del símbolo indicado en Binance Futures.
	"""
	if MODO_EJECUCION == "sim":
		print("🧪 [SIM] limpiar_ordenes_residuales no hace nada en modo sim.")
		return
	try:
		ordenes = obtener_ordenes_de_par(binance_auth, symbol, force_refresh=True)

		for orden in ordenes:
			# Verifica el clientOrderId tanto directo como dentro de "info"
			cliente_id = orden.get("clientOrderId", "") or orden.get("info", {}).get("clientOrderId", "")
			tipo_orden = orden.get("type", "") or orden.get("info", {}).get("type", "")

			# Solo apuntamos a órdenes TP/SL
			if any(x in cliente_id for x in ["TP_", "SL_"]) or tipo_orden in ["STOP_MARKET", "TAKE_PROFIT_MARKET", "LIMIT"]:
				order_id = orden.get("id") or orden.get("info", {}).get("orderId")

				if order_id:
					try:
						binance_auth.cancel_order(order_id, symbol)
						print(f"🧹 Orden TP/SL cancelada: {order_id} ({cliente_id}) en {symbol}")
					except Exception as e:
						print(f"⚠️ Error al cancelar orden {order_id} para {symbol}: {e}")
				else:
					print(f"⚠️ No se encontró ID para cancelar la orden con clientOrderId: {cliente_id}")
	except Exception as e:
		print(f"⚠️ Error obteniendo órdenes abiertas para {symbol}: {e}")

def _aliases(sym: str) -> set[str]:
	s = normalizar_par(sym).upper()      # "EDUUSDT"
	base = s.replace("USDT", "")
	return {s, f"{base}/USDT", f"{base}USDT", f"{base}/USDT:USDT"}

def _tiene_posicion_abierta(p) -> bool:
	try:
		c = float(p.get("contracts", 0) or 0)
	except Exception:
		c = 0.0
	if c != 0:
		return True
	try:
		pa = float(p.get("info", {}).get("positionAmt", 0) or 0)
	except Exception:
		pa = 0.0
	return pa != 0.0


def limpiar_ordenes_residuales():
	if MODO_EJECUCION == "sim":
		print("🧪 [SIM] limpiar_ordenes_residuales no hace nada en modo sim.")
		return
	pos = actualizar_posiciones(binance_auth, force_refresh=True)
	activos = set()
	for p in pos:
		if _tiene_posicion_abierta(p):
			activos |= _aliases(p.get("symbol", ""))

	ordenes = obtener_ordenes_abiertas(binance_auth, force_refresh=True)
	now_ms = int(time.time() * 1000)

	for o in ordenes:
		sym_raw = o.get("symbol", "")
		# si existe posición en cualquiera de los alias → no cancelar
		if _aliases(sym_raw) & activos:
			continue

		# evita falsos positivos por latencia
		ts = int(o.get("timestamp") or o.get("info", {}).get("updateTime") or now_ms)
		if now_ms - ts < 120_000:
			continue

		cid = (o.get("clientOrderId","") or o.get("info",{}).get("clientOrderId","")).upper()
		typ = (o.get("type") or o.get("info",{}).get("type","")).lower()

		if typ in ("stop_market","stop") or cid.startswith("sl_"):
			resultado_binario = 1
		elif typ in ("take_profit_market","take_profit") or cid.startswith("tp_") or typ == "limit":
			resultado_binario = 0
		else:
			print(f"Tipo residual no reconocido: tipo={typ} cid={cid}")
			continue

		try:
			binance_auth.cancel_order(o["id"], sym_raw)
			# normaliza al formato que usa tu CSV (tu normalizar_par devuelve "EDUUSDT")
			sym_canon = normalizar_par(sym_raw).upper()
			# 0 si fue SL, 1 si fue TP
			actualizar_resultado_operacion(sym_canon, resultado_binario)
			print(f"🧹 Orden residual cancelada: {o['id']} ({typ}) en {sym_raw} → resultado {resultado_binario} para {sym_canon}")
		except Exception as e:
			print(f"⚠️ No se pudo cancelar residual {o.get('id')} en {sym_raw}: {e}")

def _cancelar(binance_auth, symbol, oid, cid, ps):
	# intento por orderId + positionSide
	try:
		binance_auth.cancel_order(oid, symbol, params={"positionSide": ps})
		return True
	except Exception:
		pass
	# fallback por clientOrderId + positionSide
	try:
		binance_auth.cancel_order(None, symbol, params={"origClientOrderId": cid, "positionSide": ps})
		return True
	except Exception as e:
		print(f"⚠️ No se pudo cancelar {symbol} oid={oid} cid={cid} [{ps}]: {e}")
		return False
	
def _es_cierre(o):
	info = o.get("info", {})
	t  = (o.get("type") or info.get("type","")).upper()
	ro = o.get("reduceOnly")
	if isinstance(ro, str): ro = ro.lower() == "true"
	cp = info.get("closePosition")
	if isinstance(cp, str): cp = cp.lower() == "true"
	return bool(ro) or bool(cp) or t in ("TAKE_PROFIT","TAKE_PROFIT_MARKET","STOP","STOP_MARKET")

def limpiar_ordenes_tp(binance_auth, symbol, tipo=None):
	if MODO_EJECUCION == "sim":
		print("🧪 [SIM] limpiar_ordenes_residuales no hace nada en modo sim.")
		return
	ps_need = ("LONG" if str(tipo).upper()=="LONG" else "SHORT") if tipo else None
	ordenes = obtener_ordenes_de_par(binance_auth, symbol, force_refresh=True)
	for o in ordenes:
		info = o.get("info", {})
		cid  = (o.get("clientOrderId") or info.get("clientOrderId",""))
		t    = (o.get("type") or info.get("type","")).upper()
		ps   = (o.get("positionSide") or info.get("positionSide","")).upper()

		es_tp_tipo   = t in ("TAKE_PROFIT","TAKE_PROFIT_MARKET")
		es_tp_cid    = cid.startswith("TP_")
		es_limit_cierre = (t == "LIMIT") and _es_cierre(o)

		if not (es_tp_tipo or es_tp_cid or es_limit_cierre):
			continue
		if not _match_side(ps, ps_need):   # ← acepta BOTH
			continue

		oid = o.get("id") or info.get("orderId")
		_cancelar(binance_auth, symbol, oid, cid, ps)

def limpiar_ordenes_sl(binance_auth, symbol, tipo=None):
	if MODO_EJECUCION == "sim":
		print("🧪 [SIM] limpiar_ordenes_residuales no hace nada en modo sim.")
		return
	ps_need = ("LONG" if str(tipo).upper()=="LONG" else "SHORT") if tipo else None
	ordenes = obtener_ordenes_de_par(binance_auth, symbol, force_refresh=True)
	for o in ordenes:
		info = o.get("info", {})
		cid  = (o.get("clientOrderId") or info.get("clientOrderId",""))
		t    = (o.get("type") or info.get("type","")).upper()
		ps   = (o.get("positionSide") or info.get("positionSide","")).upper()

		es_sl_tipo = t in ("STOP","STOP_MARKET")
		es_sl_cid  = cid.startswith("SL_")
		if not ((es_sl_tipo or es_sl_cid) and _es_cierre(o)):
			continue
		if not _match_side(ps, ps_need):   # ← acepta BOTH
			continue

		oid = o.get("id") or info.get("orderId")
		_cancelar(binance_auth, symbol, oid, cid, ps)


def forzar_cierre_posicion(par, reintentos=3, espera=0.7):
	"""
	Cierra inmediatamente la posición abierta en el par especificado,
	sin validar ROI ni tiempo abierto. Se usa en casos de error en la creación
	de TP/SL u otros riesgos.
	"""
	if MODO_EJECUCION == "sim":
		print("🧪 [SIM] limpiar_ordenes_residuales no hace nada en modo sim.")
		return
	try:
		aliases_objetivo = _aliases(par)
		posicion = None

		# 🔁 Reintentos cortos para absorber latencias
		for _ in range(reintentos):
			posiciones = actualizar_posiciones(binance_auth, force_refresh=True)
			posicion = next(
				(
					p
					for p in posiciones
					if _aliases(p.get("symbol", "")) & aliases_objetivo
					and float(p.get("contracts", 0) or 0) > 0
				),
				None,
			)
			if posicion:
				break
			time.sleep(espera)

		if not posicion:
			mensaje = (
				f"⚠️ No se detectó posición abierta para {par} tras "
				f"{reintentos} reintentos en forzar_cierre_posicion."
			)
			print(mensaje)
			enviar_mensaje_telegram(
				f"{mensaje}\n"
				f"Posible posición abierta sin cierre automático en {par}. "
				f"Revisar manualmente en Binance."
			)
			return None

		par_normalizado = normalizar_par(par)
		cantidad = float(posicion.get("contracts", 0) or 0)
		if cantidad <= 0:
			print(f"⚠️ No hay contratos para cerrar en {par_normalizado}")
			return None

		# Cancelar órdenes TP/SL activas
		ordenes = obtener_ordenes_de_par(binance_auth, par_normalizado, force_refresh=True)
		for orden in ordenes:
			try:
				binance_auth.cancel_order(orden["id"], par_normalizado)
				print(f"🧹 Orden cancelada: {orden['id']}")
			except Exception as e:
				print(f"⚠️ No se pudo cancelar orden: {e}")

		# Determinar dirección y positionSide correctos
		side_raw = str(posicion.get("side", "")).upper()
		if side_raw in ("BUY", "LONG"):
			lado_orden = "sell"
			pos_side = "LONG"
		elif side_raw in ("SELL", "SHORT"):
			lado_orden = "buy"
			pos_side = "SHORT"
		else:
			print(f"⚠️ side desconocido en posición {par_normalizado}: {side_raw}")
			# fallback conservador: usar lado opuesto al tipo LONG/SHORT si lo conocés,
			# pero sin positionSide para no seguir chocando:
			lado_orden = "sell"
			pos_side = None

		params = {"positionSide": pos_side} if pos_side else {}

		# Ejecutar cierre con orden de mercado
		orden = binance_auth.create_market_order(
			symbol=par_normalizado,
			side=lado_orden,
			amount=cantidad,
			params=params,
		)

		print(f"✅ Posición en {par_normalizado} cerrada forzadamente.")
		return orden

	except Exception as e:
		print(f"⛔ Error al forzar cierre de posición en {par}: {e}")
		enviar_mensaje_telegram(
			f"⛔ Error inesperado al forzar cierre en {par}: {e}. "
			f"Revisar manualmente en Binance."
		)
		return None
