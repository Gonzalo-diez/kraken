import csv
from config import PARAMETROS

def determinar_tipo_orden(spread_pct, roi_tp):
    preferido = PARAMETROS.get("tipo_orden_preferido", "MARKET").upper()
    if preferido in ("MARKET", "LIMIT"):
        return preferido
    umbral = PARAMETROS.get("spread_maximo", 0.10)  # en %
    return "MARKET" if spread_pct <= umbral else "LIMIT"