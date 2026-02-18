from __future__ import annotations
import os
import time
from typing import Iterable, List, Optional, Dict
import pandas as pd
from collections import deque
import pyarrow.parquet as pq, pyarrow as pa

# OHLCV ccxt: [ts_ms, open, high, low, close, volume]
OHLCV = List[float]
WINDOW = {("week","15m"): 800, ("month","4h"): 1200}
LOOKBACK_EXTRA = 200  # margen para EMAs/ATR/RSI largos
# ------------------------------
# Carpetas de almacenamiento (derived + raw)
# ------------------------------
BASE_DIRS = {
    "derived": os.path.join(os.getcwd(), "Data", "Candles", "derived"),
    "raw":     os.path.join(os.getcwd(), "Data", "Candles", "raw"),
}

PARQUET_DIRS = {
    "derived": {
        "month": os.path.join(BASE_DIRS["derived"], "month"),
        "week":  os.path.join(BASE_DIRS["derived"], "week"),
    },
    "raw": {
        "month": os.path.join(BASE_DIRS["raw"], "month"),
        "week":  os.path.join(BASE_DIRS["raw"], "week"),
    },
}

for layer in PARQUET_DIRS:
    for d in PARQUET_DIRS[layer].values():
        os.makedirs(d, exist_ok=True)

# ------------------------------
# Utilidades de timeframe
# ------------------------------
_MS = 60_000
_TF_MIN: Dict[str, int] = {
	"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
	"1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480, "12h": 720,
	"1d": 1440
}
def _tf_ms(timeframe: str) -> int:
	if timeframe not in _TF_MIN:
		raise ValueError(f"timeframe no soportado: {timeframe}")
	return _TF_MIN[timeframe] * _MS

# ------------------------------
# Paths y columnas
# ------------------------------
def _canon_symbol(s: str) -> str:
	s = s.upper().strip()
	# Si ya viene con sufijo CCXT v4 (p.ej. BTC/USDT:USDT), conservarlo
	if s.endswith(":USDT"):
		return s
	# Normaliza variaciones a BASE/USDT
	if "/USDT" in s:
		base = s.split("/")[0]
		return f"{base}/USDT"
	if s.endswith("-USDT"):
		return s.replace("-USDT", "/USDT")
	if s.endswith("USDT") and "/" not in s:
		return f"{s[:-4]}/USDT"
	return s

def _pq_path(symbol: str, timeframe: str, store: str="month", layer: str="derived") -> str:
    symbol = _canon_symbol(symbol)
    base = PARQUET_DIRS[layer].get(store, PARQUET_DIRS[layer]["month"])
    name = symbol.replace(":USDT","").replace("/","-").upper()
    return os.path.join(base, f"{name}_{timeframe}.parquet")

_DERIVED_COLS = ["open_time", "open", "high", "low", "close", "volume"]

_RAW_COLS = _DERIVED_COLS + [
    "symbol",        # canon (ej: BTC/USDT o BTC/USDT:USDT)
    "timeframe",     # ej: 15m
    "exchange",      # ej: binance
    "market_type",   # spot / future (según tu exchange.options)
    "market_id",     # id interno de mercado (ccxt)
    "ingested_at",   # ISO UTC
    "is_final",      # bool
]

def _cols_for_layer(layer: str):
    return _RAW_COLS if layer == "raw" else _DERIVED_COLS

def _ensure_columns(df: pd.DataFrame, layer: str = "derived") -> pd.DataFrame:
    cols = _RAW_COLS if layer == "raw" else _DERIVED_COLS

    # Si viene vacío, devolver DF vacío con el schema correcto
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)

    # Normalizar nombres de columnas a lower
    df = df.rename(columns={c: c.lower() for c in df.columns}).copy()

    # Asegurar que existan todas las columnas del layer
    for c in cols:
        if c not in df.columns:
            df[c] = pd.Series(dtype="object" if c in ["symbol","timeframe","exchange","market_type","market_id","ingested_at"] else "float64")

    # Recortar SOLO a las columnas del layer (acá estaba el problema antes)
    df = df[cols]

    # Tipos base (OHLCV)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").astype("Int64")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Quitar filas sin timestamp
    df.dropna(subset=["open_time"], inplace=True)
    df["open_time"] = df["open_time"].astype("int64")

    if layer == "raw":
        # Metadata: tipos y limpieza
        df["symbol"] = df["symbol"].astype(str).str.upper()
        df["timeframe"] = df["timeframe"].astype(str)
        df["exchange"] = df["exchange"].astype(str).str.lower()
        df["market_type"] = df["market_type"].astype(str).str.lower()

        # market_id puede ser None
        df["market_id"] = df["market_id"].astype("object")

        # ingested_at: string ISO, si viene NaN se deja como NaN (se completa al crear)
        df["ingested_at"] = df["ingested_at"].astype("object")

        # is_final: boolean “real”
        # (pandas a veces lo trae como float/obj)
        df["is_final"] = df["is_final"].astype("boolean")

    return df

# ------------------------------
# IO CSV
# ------------------------------
def write_candles(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    store: str = "month",
    layer: str = "derived"
) -> None:
    """
    Escribe candles a parquet con schema consistente por layer.
    - derived: solo OHLCV
    - raw: OHLCV + metadata
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Elegir columnas según layer
    cols = _RAW_COLS if layer == "raw" else _DERIVED_COLS

    # Normalizar schema según layer (recorta y tipa)
    df = _ensure_columns(df, layer=layer)

    path = _pq_path(symbol, timeframe, store, layer)

    if df.empty:
        # Crear parquet vacío con el schema correcto del layer
        empty_df = pd.DataFrame(columns=cols)
        table = pa.Table.from_pandas(empty_df, preserve_index=False)
        pq.write_table(table, path, compression="zstd")
        return

    # Normalización final (orden + PK)
    df = df.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last")

    # Escribir parquet
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="zstd")

def _read_tail_parquet(path: str, max_rows: int | None, cols: list[str], layer: str = "derived") -> pd.DataFrame:
    """
    Lee parquet completo o solo el tail (últimas N filas) de forma eficiente.
    - cols: columnas a leer (depende del layer)
    - layer: "derived" o "raw" (para _ensure_columns)
    """
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)

    # Si max_rows es None o 0, leemos todo
    if not max_rows:
        df_all = pd.read_parquet(path, columns=cols)
        return _ensure_columns(df_all, layer=layer)

    pf = pq.ParquetFile(path)
    rows_needed = int(max_rows)
    batches: list[pd.DataFrame] = []

    # leer row groups desde el final hasta completar N
    for rg in range(pf.num_row_groups - 1, -1, -1):
        table = pf.read_row_group(rg, columns=cols)
        df_rg = table.to_pandas()
        batches.append(df_rg)
        rows_needed -= len(df_rg)
        if rows_needed <= 0:
            break

    if not batches:
        return pd.DataFrame(columns=cols)

    df = pd.concat(reversed(batches), ignore_index=True)

    # Asegurar schema y devolver solo el tail exacto
    df = df.tail(max_rows)
    return _ensure_columns(df, layer=layer)

def read_candles(
    symbol: str,
    timeframe: str,
    store: str = "month",
    max_rows: int | None = None,
    layer: str = "derived"
) -> pd.DataFrame:
    cols = _cols_for_layer(layer)
    path = _pq_path(symbol, timeframe, store, layer)

    df = _read_tail_parquet(path, max_rows, cols=cols, layer=layer)
    if df.empty:
        return df

    df = _ensure_columns(df, layer=layer)

    # normaliza índice temporal
    df = df.copy()
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    ts = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.insert(0, "timestamp", ts)
    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)
    return df

def last_open_time(symbol: str, timeframe: str, store: str="month", layer: str="derived") -> Optional[int]:
	df = read_candles(symbol, timeframe, store, max_rows=1_000, layer=layer)  # lee poco
	if df.empty:
		return None
	return int(df["open_time"].max())

def save_batch(
    symbol: str,
    timeframe: str,
    rows: Iterable[OHLCV],
    store: str = "month",
    layer: str = "derived",
    exchange=None,              # <- opcional, solo para completar metadata en raw
    exchange_name: str = "binance",
) -> int:
    # 1) construir DF nuevo desde OHLCV
    new = pd.DataFrame(list(rows), columns=["open_time", "open", "high", "low", "close", "volume"])
    if new.empty:
        return 0

    # 2) si es RAW, inyectar metadata (antes de _ensure_columns para que exista schema)
    if layer == "raw":
        sym = _canon_symbol(symbol)
        new["symbol"] = sym
        new["timeframe"] = timeframe
        new["exchange"] = exchange_name

        # market_type (spot/future) si está disponible
        market_type = None
        try:
            market_type = getattr(exchange, "options", {}).get("defaultType", None) if exchange else None
        except Exception:
            market_type = None
        new["market_type"] = (market_type or "unknown")

        # market_id desde ccxt si se puede
        market_id = None
        if exchange is not None:
            try:
                m = exchange.market(sym)
                market_id = m.get("id")
            except Exception:
                market_id = None
        new["market_id"] = market_id

        # trazabilidad
        new["ingested_at"] = pd.Timestamp.utcnow().isoformat()
        new["is_final"] = True

    # 3) normalizar schema según layer
    new = _ensure_columns(new, layer=layer)

    # 4) leer existente (del mismo layer!)
    cur = read_candles(symbol, timeframe, store, layer=layer)
    if not cur.empty:
        cur = cur.reset_index(drop=True)
    cur = _ensure_columns(cur, layer=layer)

    # 5) filtrar los que ya existen por PK lógico
    exist = set(cur["open_time"].astype("int64")) if not cur.empty else set()
    new = new[~new["open_time"].isin(exist)]
    if new.empty:
        return 0

    # 6) merge + dedup
    frames = [cur, new] if not cur.empty else [new]
    merged = pd.concat(frames, ignore_index=True, copy=False)
    merged.sort_values("open_time", inplace=True)
    merged.drop_duplicates(subset=["open_time"], keep="last", inplace=True)

    # 7) GAP CHECK
    diffs = merged["open_time"].diff().dropna()
    expected = _tf_ms(timeframe)
    max_gap = diffs.max() if len(diffs) else 0
    if max_gap > expected * 1.5:
        print(f"⚠ GAP detectado | {symbol} | {timeframe} | store={store} | layer={layer} | max_gap_ms={max_gap}")

    # 8) escribir
    write_candles(symbol, timeframe, merged, store, layer=layer)
    return len(new)

# ------------------------------
# Backoff simple para 429/-1003
# ------------------------------
def _retry_fetch_ohlcv(exchange, symbol: str, timeframe: str, since=None, limit: int = 200):
	delays = [0.5, 1, 2, 4]
	last_err = None
	for d in delays + [None]:
		try:
			return exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
		except Exception as e:
			msg = str(e).lower()
			last_err = e
			if d is None or ("-1003" not in msg and "429" not in msg and "too many requests" not in msg):
				raise
			time.sleep(d)
	# fallback
	if last_err:
		raise last_err

# ------------------------------
# Update con auto-backfill por store
# ------------------------------
def update_from_exchange(
	exchange,
	symbol: str,
	timeframe: str,
	limit: int = 200,
	store: str = "month",
	layer: str = "derived"
) -> int:
	"""
	- store="month": objetivo ~1 mes (15m→3000, 4h→200, 1h→800).
	- store="week" : objetivo ~1 semana (15m→700, 4h→42, 1h→168).
	Luego incremental con since hasta 'limit'.
	"""
	# objetivos por TF y store
	if store == "month":
		objetivo_map = {"15m": 3000, "1h": 800, "4h": 200, "1d": 200}
	else:  # "week"
		objetivo_map = {"15m": 700, "1h": 168, "4h": 42, "1d": 14}

	objetivo = objetivo_map.get(timeframe, max(200, limit))
	symbol_binance = _canon_symbol(symbol)
	cur = read_candles(symbol_binance, timeframe, store, layer=layer)
	n_actual = len(cur)

	# Backfill si falta histórico
	if n_actual < objetivo:
		ohlcv = _retry_fetch_ohlcv(exchange, symbol_binance, timeframe, since=None, limit=objetivo)
		# algunos exchanges devuelven menos que 'objetivo'; igual guardamos lo recibido
		return save_batch(symbol_binance, timeframe, ohlcv, store, layer=layer, exchange=exchange)

	# Incremental: solo nuevas desde la última cerrada
	last_ts = int(cur["open_time"].max())
	since = last_ts + _tf_ms(timeframe)
	ohlcv = _retry_fetch_ohlcv(exchange, symbol_binance, timeframe, since=since, limit=limit)
	ohlcv = [r for r in ohlcv if r and r[0] > last_ts]
	return save_batch(symbol_binance, timeframe, ohlcv, store, layer=layer, exchange=exchange)

def update_raw_from_exchange(exchange, symbol: str, timeframe: str, limit: int=200, store: str="month") -> int:
    return update_from_exchange(exchange, symbol, timeframe, limit=limit, store=store, layer="raw")

def _fetch_all_ohlcv(exchange, symbol: str, timeframe: str, store: str = "month", limit: int = 1000, layer: str = "derived") -> int:
	"""
	Descarga TODO el histórico disponible en el exchange para el par/timeframe,
	paginando con 'since' hacia adelante hasta que no queden velas nuevas.
	Guarda en CSV con append seguro (PK=open_time).
	"""
	symbol = _canon_symbol(symbol)
	tf = _tf_ms(timeframe)
	saved = 0

	# si ya hay datos, continúa desde la última cerrada; si no, arranca desde 0
	last_ts = last_open_time(symbol, timeframe, store, layer=layer)
	since = 0 if last_ts is None else last_ts + tf

	while True:
		ohlcv = _retry_fetch_ohlcv(exchange, symbol, timeframe, since=since, limit=limit)
		if not ohlcv:
			break
		# filtrar duplicados por si el exchange devuelve solapado
		ohlcv = [r for r in ohlcv if r and (last_ts is None or r[0] > last_ts)]
		if not ohlcv:
			break
		saved += save_batch(symbol, timeframe, ohlcv, store, layer=layer, exchange=exchange)
		since = ohlcv[-1][0] + tf

		# cortes de seguridad para no ciclar
		if len(ohlcv) < limit:
			# probablemente alcanzamos el final histórico
			break
	return saved

def backfill_full_month_4h(exchange, symbol: str) -> int:
	"""Histórico completo 4h en carpeta month."""
	return _fetch_all_ohlcv(exchange, symbol, "4h", store="month", limit=1000)

def backfill_full_week_15m(exchange, symbol: str) -> int:
	"""Histórico completo 15m en carpeta week."""
	return _fetch_all_ohlcv(exchange, symbol, "15m", store="week", limit=1000)

# ==============================
# FEATURES: rutas y utilidades
# ==============================
FEATURES_DIRS = {
	"month": os.path.join(os.getcwd(), "Data", "Features", "month"),
	"week":  os.path.join(os.getcwd(), "Data", "Features", "week"),
}
for d in FEATURES_DIRS.values():
	os.makedirs(d, exist_ok=True)

def _pq_feat_path(symbol: str, timeframe: str, store: str="month") -> str:
	symbol = _canon_symbol(symbol)
	base = FEATURES_DIRS.get(store, FEATURES_DIRS["month"])
	name = symbol.replace(":USDT","").replace("/","-").upper()
	return os.path.join(base, f"{name}_{timeframe}.parquet")

_FEAT_PK = ["open_time"]

# ==============================
# Cálculo de features (sin libs extra)
# ==============================
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
	"""
	Entrada: df con columnas open_time, open, high, low, close, volume ordenadas por tiempo.
	Salida: DataFrame con open_time + columnas de features.
	"""
	if df.empty:
		return pd.DataFrame(columns=["open_time"])
	df = df.sort_values("open_time").reset_index(drop=True)

	out = pd.DataFrame()
	out["open_time"] = df["open_time"].astype("int64")

	close = pd.to_numeric(df["close"], errors="coerce")
	high  = pd.to_numeric(df["high"], errors="coerce")
	low   = pd.to_numeric(df["low"], errors="coerce")
	vol   = pd.to_numeric(df["volume"], errors="coerce")
	open_ = pd.to_numeric(df["open"], errors="coerce")

	# EMAs
	for span in (9, 20, 50, 200):
		out[f"ema{span}"] = close.ewm(span=span, adjust=False).mean()

	# RSI(14)
	delta = close.diff()
	gain = delta.clip(lower=0.0)
	loss = -delta.clip(upper=0.0)
	roll = 14
	avg_gain = gain.ewm(alpha=1/roll, adjust=False).mean()
	avg_loss = loss.ewm(alpha=1/roll, adjust=False).mean()
	rs = avg_gain / avg_loss.replace(0, pd.NA)
	out["rsi14"] = 100 - (100 / (1 + rs))

	# ATR(14)
	prev_close = close.shift(1)
	tr = pd.concat([(high - low),
					(high - prev_close).abs(),
					(low  - prev_close).abs()], axis=1).max(axis=1)
	out["atr14"] = tr.ewm(alpha=1/roll, adjust=False).mean()

	# Bollinger(20)
	bb_n = 20
	ma20 = close.rolling(bb_n).mean()
	sd20 = close.rolling(bb_n).std(ddof=0)
	out["bb_mid20"]   = ma20
	out["bb_upper20"] = ma20 + 2*sd20
	out["bb_lower20"] = ma20 - 2*sd20
	out["bb_width20"] = (out["bb_upper20"] - out["bb_lower20"]) / ma20

	# MACD(12,26,9)
	ema12 = close.ewm(span=12, adjust=False).mean()
	ema26 = close.ewm(span=26, adjust=False).mean()
	macd = ema12 - ema26
	macd_signal = macd.ewm(span=9, adjust=False).mean()
	out["macd"] = macd
	out["macd_signal"] = macd_signal
	out["macd_hist"] = macd - macd_signal

	# Volumen relativo
	vol_sma20 = vol.rolling(20).mean()
	out["volume_sma20"] = vol_sma20
	out["volume_rel"]   = vol / vol_sma20

	# Geometría de vela
	body = close - open_
	upper_wick = (high - pd.concat([open_, close], axis=1).max(axis=1)).clip(lower=0.0)
	lower_wick = (pd.concat([open_, close], axis=1).min(axis=1) - low).clip(lower=0.0)
	out["body"] = body
	out["upper_wick"] = upper_wick
	out["lower_wick"] = lower_wick

	# Retornos y pendiente
	out["ret_1"] = close.pct_change(1)
	out["ret_4"] = close.pct_change(4)
	out["ema20_slope"] = out["ema20"].diff()

	# ADX(14) liviano
	plus_dm  = (high.diff()).where((high.diff() >  (low.diff().abs())) & (high.diff() > 0), 0.0)
	minus_dm = (low.diff().abs()).where((low.diff().abs() > high.diff()) & (low.diff() > 0), 0.0)
	tr_smooth = tr.ewm(alpha=1/roll, adjust=False).mean()
	plus_di  = 100 * (plus_dm.ewm(alpha=1/roll, adjust=False).mean() / tr_smooth)
	minus_di = 100 * (minus_dm.ewm(alpha=1/roll, adjust=False).mean() / tr_smooth)
	dx = ((plus_di - minus_di).abs() / (plus_di + minus_di)) * 100
	out["adx14"] = dx.ewm(alpha=1/roll, adjust=False).mean()

	return out

# ==============================
# IO de Features (Parquet) con upsert por open_time
# ==============================
def _ensure_feat_columns(df_feat: pd.DataFrame) -> pd.DataFrame:
	if df_feat is None or df_feat.empty:
		return pd.DataFrame(columns=["open_time"])
	df_feat = df_feat.copy()
	df_feat["open_time"] = pd.to_numeric(df_feat["open_time"], errors="coerce").astype("Int64")
	df_feat.dropna(subset=["open_time"], inplace=True)
	df_feat["open_time"] = df_feat["open_time"].astype("int64")
	return df_feat

def read_features(symbol: str, timeframe: str, store: str="month", max_rows: int|None=None) -> pd.DataFrame:
	import pyarrow.parquet as pq
	path = _pq_feat_path(symbol, timeframe, store)
	if not os.path.exists(path):
		return pd.DataFrame()
	if max_rows is None:
		return _ensure_feat_columns(pd.read_parquet(path))
	# tail eficiente por row groups
	pf = pq.ParquetFile(path)
	rows_needed, batches = max_rows, []
	for rg in range(pf.num_row_groups - 1, -1, -1):
		table = pf.read_row_group(rg)
		df_rg = table.to_pandas()
		batches.append(df_rg)
		rows_needed -= len(df_rg)
		if rows_needed <= 0:
			break
	df = pd.concat(reversed(batches), ignore_index=True)
	return _ensure_feat_columns(df.tail(max_rows))

def _align_union_cols(*dfs: pd.DataFrame) -> list[pd.DataFrame]:
	# Une schemas y alinea columnas antes del concat
	cols = sorted(set().union(*[set(d.columns) for d in dfs if d is not None and not d.empty]))
	if not cols:
		return [pd.DataFrame()]
	out = []
	for d in dfs:
		if d is None or d.empty:
			continue
		dd = d.reindex(columns=cols).copy()
		# tipos consistentes: PK int64, resto float
		if "open_time" in dd.columns:
			dd["open_time"] = pd.to_numeric(dd["open_time"], errors="coerce").astype("Int64")
			dd.dropna(subset=["open_time"], inplace=True)
			dd["open_time"] = dd["open_time"].astype("int64")
		for c in cols:
			if c != "open_time":
				dd[c] = pd.to_numeric(dd[c], errors="coerce")
		out.append(dd)
	return out

def write_features(symbol: str, timeframe: str, df_feat: pd.DataFrame, store: str="month") -> None:
	df_feat = _ensure_feat_columns(df_feat)
	path = _pq_feat_path(symbol, timeframe, store)

	# leer existente de forma segura
	try:
		exist = read_features(symbol, timeframe, store)
	except Exception:
		exist = pd.DataFrame()

	# ⬇⬇⬇  FIX: filtrar vacíos y alinear schemas antes del concat
	frames = _align_union_cols(exist, df_feat)
	if len(frames) == 0:
		merged = pd.DataFrame(columns=["open_time"])
	elif len(frames) == 1:
		merged = frames[0].sort_values("open_time")
	else:
		merged = pd.concat(frames, ignore_index=True, copy=False)
		merged.sort_values("open_time", inplace=True)
		merged.drop_duplicates(subset=["open_time"], keep="last", inplace=True)
	# ⬆⬆⬆

	table = pa.Table.from_pandas(merged, preserve_index=False)
	pq.write_table(table, path, compression="zstd")
	
# ==============================
# Materialización incremental de features
# ==============================
def upsert_features_from_candles(symbol: str, timeframe: str, store: str="month",
								 tail_rows: int|None=None) -> int:
	"""
	Recalcula features usando el tail más reciente de velas, con margen de lookback.
	Devuelve cuántas filas recientes se escriben/actualizan.
	"""
	default_window = WINDOW.get((store, timeframe), 1000)
	n = tail_rows or default_window
	df = read_candles(symbol, timeframe, store, max_rows=n + LOOKBACK_EXTRA)
	if df.empty:
		return 0
	feats = compute_features(df[["open_time","open","high","low","close","volume"]])
	feats_tail = feats.tail(n).reset_index(drop=True)
	write_features(symbol, timeframe, feats_tail, store)
	return len(feats_tail)

# ==============================
# Wrapper: actualizar velas y luego features
# ==============================
def update_from_exchange_with_features(exchange, symbol: str, timeframe: str,
									   limit: int = 200, store: str = "month") -> dict:
	"""
	Descarga nuevas velas. Si no hubo nuevas, no recalcula features.
	Si hubo N nuevas, recalcula exactamente N filas + LOOKBACK_EXTRA interno.
	"""
	added = update_from_exchange(exchange, symbol, timeframe, limit=limit, store=store)
	if added <= 0:
		return {"candles_added": 0, "features_upserted": 0}

	# N nuevas → recalculo mínimo viable
	updated = upsert_features_from_candles(symbol, timeframe, store, tail_rows=added)
	return {"candles_added": added, "features_upserted": updated}

# ==============================
# Dataset listo para ML (join OHLCV + Features)
# ==============================
def get_ml_ready(symbol: str, timeframe: str, store: str="month",
				 max_rows: int|None=None) -> pd.DataFrame:
	"""
	Devuelve un DataFrame con open_time + OHLCV + features alineados por PK.
	"""
	candles = read_candles(symbol, timeframe, store, max_rows=max_rows)
	if candles.empty:
		return pd.DataFrame()
	candles = candles.reset_index(drop=False)
	# conservar sólo las columnas base
	candles = candles[["open_time","open","high","low","close","volume"]]
	feats = read_features(symbol, timeframe, store, max_rows=max_rows)
	if feats.empty:
		return candles
	merged = candles.merge(feats, on="open_time", how="left")
	merged.sort_values("open_time", inplace=True)
	return merged.reset_index(drop=True)