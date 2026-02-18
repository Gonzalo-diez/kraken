from datetime import datetime, timedelta
import time
from utils import normalizar_par

# Parámetros de frecuencia de actualización
CACHE_TIMEOUT = 30  # segundos

# Variables cacheadas
posiciones_cache = []
precio_actual_cache = {}
ultima_actualizacion_posiciones = datetime.min
ultima_actualizacion_precios = {}
ordenes_cache = []
ultima_actualizacion_ordenes = datetime.min
ticker_cache = {}
ultima_actualizacion_ticker = {}
apalancamientos_configurados = {}
ohlcv_cache = {}

def actualizar_posiciones(binance_auth, force_refresh=False):
    global posiciones_cache, ultima_actualizacion_posiciones
    ahora = datetime.now()
    if force_refresh or (ahora - ultima_actualizacion_posiciones > timedelta(seconds=CACHE_TIMEOUT)):
        posiciones_cache = binance_auth.fetch_positions()
        ultima_actualizacion_posiciones = ahora
    return posiciones_cache

def obtener_precio_actual(exchange, symbol):
    ahora = datetime.now()
    if (symbol not in precio_actual_cache) or (ahora - ultima_actualizacion_precios.get(symbol, datetime.min) > timedelta(seconds=10)):
        try:
            ticker = exchange.fetch_ticker(symbol)
            precio_actual_cache[symbol] = ticker['last']
            ultima_actualizacion_precios[symbol] = ahora
        except Exception as e:
            print(f"❌ Error al obtener precio de {symbol}: {e}")
            return None
    return precio_actual_cache[symbol]

def obtener_ordenes_abiertas(binance_auth, force_refresh=False):
    global ordenes_cache, ultima_actualizacion_ordenes
    ahora = datetime.now()
    if force_refresh or (ahora - ultima_actualizacion_ordenes > timedelta(seconds=30)):
        try:
            ordenes_cache = binance_auth.fetch_open_orders()
            ultima_actualizacion_ordenes = ahora
        except Exception as e:
            print(f"❌ Error al obtener órdenes abiertas: {e}")
            return []
    return ordenes_cache

def obtener_ordenes_de_par(binance_auth, symbol, force_refresh=False):
    todas = obtener_ordenes_abiertas(binance_auth, force_refresh=force_refresh)
    s_obj = normalizar_par(symbol)
    return [o for o in todas if normalizar_par(o['symbol']) == s_obj]

def obtener_ticker(exchange, symbol):
    ahora = datetime.now()
    if (symbol not in ticker_cache) or (ahora - ultima_actualizacion_ticker.get(symbol, datetime.min) > timedelta(seconds=10)):
        try:
            ticker_cache[symbol] = exchange.fetch_ticker(symbol)
            ultima_actualizacion_ticker[symbol] = ahora
        except Exception as e:
            print(f"❌ Error al obtener ticker de {symbol}: {e}")
            return None
    return ticker_cache[symbol]

def establecer_apalancamiento(binance_auth, symbol, leverage):
    try:
        # Verificar si ya fue configurado este apalancamiento
        if apalancamientos_configurados.get(symbol) == leverage:
            return True  # Ya está configurado

        # Establecer apalancamiento en Binance
        binance_auth.set_leverage(leverage, symbol)

        # Guardar en cache
        apalancamientos_configurados[symbol] = leverage
        print(f"⚙️ Apalancamiento configurado: {symbol} → x{leverage}")
        return True

    except Exception as e:
        print(f"❌ Error al establecer apalancamiento para {symbol}: {e}")
        return False
    
def obtener_ohlcv(exchange, par, timeframe, limit=200, cache_tiempo=30):
    clave = f"{par}_{timeframe}"
    ahora = time.time()

    if clave in ohlcv_cache:
        datos, timestamp = ohlcv_cache[clave]
        if ahora - timestamp < cache_tiempo:
            return datos

    # Si no hay cache o está vencida
    datos = exchange.fetch_ohlcv(par, timeframe, limit=limit)
    ohlcv_cache[clave] = (datos, ahora)
    return datos

def obtener_apalancamiento_real(symbol):
    """
    Obtiene el apalancamiento real del par desde el cache de posiciones.
    """
    for posicion in posiciones_cache:
        if posicion['symbol'] == symbol:
            return int(posicion.get('leverage', 10))
    return 10  # Valor por defecto si no se encuentra
