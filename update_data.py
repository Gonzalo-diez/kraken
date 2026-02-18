import time
from datetime import datetime

from binance_client import exchange
from config import PARES
from utils import normalizar_par
from data_lake import update_from_exchange_with_features, update_raw_from_exchange

# Qué timeframes y stores queremos mantener al día
TF_STORE_CONFIG = [
    ("4h", "month"),  # histórico principal largo
    ("15m", "week"),  # histórico operativo corto
]


def construir_lista_pares():
    """
    Junta pares core + satélite definidos en config.PARES
    y devuelve una lista sin duplicados.
    """
    pares_core = PARES.get("core", [])
    pares_satelite = PARES.get("satelite", [])
    pares = sorted(set(pares_core + pares_satelite))
    return pares


def actualizar_candles_y_features_una_vez():
    """
    Hace UNA pasada de actualización de velas + features
    para todos los pares y todas las combinaciones (timeframe, store)
    definidas en TF_STORE_CONFIG.
    """
    pares = construir_lista_pares()
    ahora = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ahora} UTC] 🔄 Actualizando candles + features para {len(pares)} pares...")

    for par in pares:
        symbol = normalizar_par(par)
        for timeframe, store in TF_STORE_CONFIG:
            try:
                res = update_from_exchange_with_features(
                    exchange,
                    symbol,
                    timeframe=timeframe,
                    store=store,
                )
                update_raw_from_exchange(exchange, symbol, timeframe=timeframe, store=store)
                candles_added = res.get("candles_added", 0)
                feats_upd = res.get("features_upserted", 0)
                print(
                    f"  ✔ {symbol} [{timeframe} | {store}] → "
                    f"{candles_added} candles nuevas, {feats_upd} features upserted."
                )
            except Exception as e:
                print(f"  ❌ Error en {symbol} [{timeframe} | {store}]: {e}")


def dormir_hasta_siguiente_15m():
    """
    Duerme hasta el próximo múltiplo de 15 minutos, con un pequeño margen.
    Ej: si son 10:07, se despierta aprox. 10:15:05.
    """
    ahora = time.time()
    bloque = 15 * 60  # 15 minutos en segundos
    siguiente = (int(ahora // bloque) + 1) * bloque + 5  # +5s de margen
    sleep_secs = max(10, int(siguiente - ahora))
    prox = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{prox} UTC] 🕒 Próxima actualización en {sleep_secs} segundos.\n")
    time.sleep(sleep_secs)


def main():
    # Loop infinito: actualiza y espera al próximo bloque de 15m
    while True:
        actualizar_candles_y_features_una_vez()
        dormir_hasta_siguiente_15m()


if __name__ == "__main__":
    main()
