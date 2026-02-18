import os

# Variables globales iniciales del sistema de trading
drawdown_acumulado = 0.0
contador_sl_consecutivos = 0

# Memoria precio extremo
PRECIO_EXTREMO_POR_PAR = {}

# Parámetros dinamicos
PARAMETROS_DINAMICOS_ACTUALES = {}

# Parámetros generales del sistema
PARAMETROS = {
    "timeframe_base": "4h",
    "lookback_velas_score": 20,
    # 📊 Indicadores técnicos mínimos
    "atr_dinamico_por_adx": {
        "minimo": 0.0025,
        "medio": 0.005,
        "alto": 0.1
    },
    "adx_minimo": 25,
    "volumen_ratio_minimo": 0.2,

    # 🎯 Score técnico mínimo requerido para validar una señal
    "score_minimo": 20,        # mínimo aceptable para ejecutar una señal
    "score_medio": 25,         # rango típico para señales confiables
    "score_alto": 30,          # señales fuertes
    "score_scalp_min": 25,     # umbral más bajo para scalping

    # 📈 ROI esperado para validar señales
    "roi_bajo": 0.5,
    "roi_minimo": 1.0,
    "roi_medio": 1.5,
    "roi_alto": 2.0,
    "roi_neto_minimo": 2.5,
    "roi_scalp_min": 3,

    # ⚠️ Validaciones de ejecución
    "spread_maximo": 0.5,
    "max_sl_consecutivos": 12,
    "max_drawdown_diario": 15,
    "max_posiciones_abiertas": 4,
    "max_posiciones_por_par": 1,

    # 🎯 Ajuste de ROI mínimo para SL/TP dinámicos
    "roi_minimo_tp_dinamico": 0.05,
    "roi_minimo_sl_dinamico": 0.05,
    
    # Tipo orden
    "tipo_orden_preferido": "MIXTO",

    # 💰 Multiplicadores de ROI neto por score
    "roi_neto_multipliers": {
        "score>=90": 1.3,
        "score>=85": 1.15,
        "score>=80": 1.0,
        "score>=75": 0.9,
        "score<75": 0.8,
    },

    # 🧠 Clasificación de señales
    "roi_ultra": 20,
    "score_ultra": 50,

    "roi_premium": 10,
    "score_premium": 55,

    "roi_basica": 1,
    "score_basica": 30,

    
    # 🔍 Parámetros auxiliares
    "porcentaje_minimo": 0.1,
    "factor_volumen_minimo": 0.1,
    "factor_spread_maximo": 0.015,
    "volumen_minimo_actual": 5000,
    
    # Volumen
    "volumen_relajado": 300000,
    "volumen_medio": 800000,
    "volumen_estricto": 1500000,

    # Spread
    "spread_bajo": 0.10,
    "spread_medio": 0.20,
    "spread_alto": 0.30,
    "spread_umbral_limit": 0.02,
    
    "volumen_minimo_24h": 1_000_000,
    
    # Trailing stop
    "trailing_stop_activo": True,
    
    # Trailing take profit
    "trailing_take_profit": True,
    
    # Regimen de mercado
    "regimen_mercado": "transicional",
    
    "debug_score": True,
	"debug_score_detalle": False,
}

# --- Scoring por capas (anti-monolítico) ---
PARAMETROS["score_layers"] = {
    "pesos": {
        "base": 1.0,          # tendencia/momentum manda
        "confirmacion": 0.8,  # calidad de entrada
        "riesgo": 1.0         # se aplica con alpha
    },
    "alpha_riesgo": {
        "core": 0.55,         # menos conservador (captura tendencia líder)
        "satelite": 0.85      # más conservador en alts
    },
    # regla clave: RSI alto NO es malo si ADX fuerte (continuación)
    "rsi_sobrecompra_perdon_si_adx_ge": 30,
    "rsi_sobrecompra_umbral": 70,
    "rsi_sobrecompra_factor_riesgo": 0.35,  # reduce penalizaciones por RSI alto en tendencia
}

MARGEN_MINIMO_TP = 0.005 

SCORE_WEIGHTS = {
    # Tendencia y Momentum
    "ema_crossover": 20,
    "macd_confirmation": 15,
    "adx_20": 5,
    "adx_30": 10,
    "adx_40": 15,
    "adx_bajo_penalizacion": -10,

    # RSI
    "rsi_zona_neutra": 5,
    "rsi_extremo": 12,           # RSI < 30 o > 70
    "rsi_conservador": 6,        # RSI < 40 o > 60 (sin duplicar con extremo)

    # Bandas de Bollinger
    "bb_inferior": 8,            # LONG
    "bb_superior": 8,            # SHORT
    "bb_centro": 4,

    # Rebotes agresivos (evaluados también como patrón independiente)
    "rebote_ema_close": 5,
    "rebote_vela_fuerte": 4,
    "rebote_volumen": 5,
    "estructura_vela_fuerte": 5,

    # Confirmaciones adicionales (peso leve pero suman)
    "volumen_sobre_promedio": 5,
    "validacion_multiframe": 3,

    # Diagnóstico técnico complementario (opcional)
    "score_extra_patron": 3,
    
    # RSI ideal
    "rsi_zona_fuerte": 5,
    
    # Penalización RSI
    "penalizacion_rsi_sobrecompra": 5,
    "penalizacion_rsi_sobreventa": 5,
    "penalizacion_divergencia_oculta": 5,
}


PORCENTAJE_INVERSION = [
    {"roi": 3, "score": 80, "porcentaje": 0.25},
    {"roi": 2, "score": 70, "porcentaje": 0.20},
    {"roi": 1.5, "score": 60, "porcentaje": 0.15},
    {"roi": 1, "score": 50, "porcentaje": 0.10}
]

PARES = {
    "core": ["1INCH/USDT", "AAVE/USDT", "ACH/USDT", "ADA/USDT", "AGLD/USDT", "ALGO/USDT", "ANKR/USDT", "APE/USDT", "API3/USDT", "APT/USDT", "ARB/USDT",
 "ARPA/USDT", "ATOM/USDT", "AVAX/USDT", "AXL/USDT", "BAND/USDT", "BAT/USDT", "BICO/USDT", "BLZ/USDT", "BNB/USDT", "BNX/USDT", "BOME/USDT", "BOND/USDT", "BSV/USDT", "BTC/USDT",
 "CELO/USDT", "CELR/USDT", "CFX/USDT", "CHESS/USDT", "CHR/USDT", "CKB/USDT", "COMP/USDT", "COTI/USDT", "CTK/USDT", "CTSI/USDT", "CVC/USDT", "CYBER/USDT", "DASH/USDT", "DEGO/USDT",
 "DENT/USDT", "DEXE/USDT", "DGB/USDT", "DIA/USDT", "DOGE/USDT", "DOT/USDT", "DUSK/USDT", "EDU/USDT", "ENS/USDT", "ETC/USDT", "ETH/USDT", "FET/USDT", "FIL/USDT",
 "FLM/USDT", "FLUX/USDT", "FORTH/USDT", "FTT/USDT", "FXS/USDT", "GAS/USDT", "GLM/USDT", "GLMR/USDT", "GMT/USDT", "GRT/USDT", "GTC/USDT", "HBAR/USDT", "HFT/USDT", "HIFI/USDT", "HIGH/USDT",
 "HIVE/USDT", "HOOK/USDT", "HOT/USDT", "ICX/USDT", "ID/USDT", "ILV/USDT", "INJ/USDT", "IOTA/USDT", "IOTX/USDT", "JOE/USDT", "JTO/USDT", "JUP/USDT", "KAS/USDT", "KAVA/USDT", "KLAY/USDT",
 "KNC/USDT", "KSM/USDT", "LDO/USDT", "LINA/USDT", "LINK/USDT", "LOOM/USDT", "LPT/USDT", "LQTY/USDT", "LRC/USDT", "LSK/USDT", "LTC/USDT", "MAGIC/USDT", "MANA/USDT", "MAV/USDT", "MBOX/USDT", "MDT/USDT", "MEME/USDT", "METIS/USDT", "MKR/USDT", "MLN/USDT", "NEAR/USDT", "NEO/USDT", "NKN/USDT", "NMR/USDT", "OCEAN/USDT", "OGN/USDT",
 "OMG/USDT", "ONDO/USDT", "ONG/USDT", "ONT/USDT", "OP/USDT", "ORBS/USDT", "ORDI/USDT", "OXT/USDT", "PENDLE/USDT", "PEOPLE/USDT", "PERP/USDT", "PHA/USDT", "PHB/USDT", "POLYX/USDT",
 "PORTAL/USDT", "POWR/USDT", "PROM/USDT", "PYTH/USDT", "QNT/USDT", "RAD/USDT", "RARE/USDT", "RDNT/USDT", "REEF/USDT", "REN/USDT", "RIF/USDT", "RLC/USDT", "ROSE/USDT", "RPL/USDT", "RSR/USDT",
 "RUNE/USDT", "RVN/USDT", "SAND/USDT", "SC/USDT", "SCRT/USDT", "SEI/USDT", "SFP/USDT", "SKL/USDT", "SLP/USDT", "SNT/USDT", "SNX/USDT", "SOL/USDT", "SOLV/USDT", "SONIC/USDT",
 "SPELL/USDT", "SPX/USDT", "SSV/USDT", "STEEM/USDT", "STG/USDT", "STMX/USDT", "STORJ/USDT", "STRAX/USDT", "STRK/USDT", "STX/USDT", "SUI/USDT", "SUN/USDT", "SUPER/USDT",
 "SUSHI/USDT", "SWARMS/USDT", "SWELL/USDT", "SXP/USDT", "SYS/USDT", "T/USDT", "TAO/USDT", "THE/USDT", "THETA/USDT", "TIA/USDT", "TLM/USDT", "TOKEN/USDT", "TON/USDT",
 "TRB/USDT", "TRU/USDT", "TRUMP/USDT", "TRX/USDT", "TURBO/USDT", "TUT/USDT", "TWT/USDT", "UMA/USDT", "UNFI/USDT", "UNI/USDT", "USDC/USDT", "USTC/USDT", "UXLINK/USDT", "VANA/USDT", "VANRY/USDT",
 "VELODROME/USDT", "VET/USDT", "VIC/USDT", "VINE/USDT", "VIRTUAL/USDT", "VOXEL/USDT", "VTHO/USDT", "VVV/USDT", "W/USDT", "WAL/USDT", "WAVES/USDT", "WAXP/USDT", "WIF/USDT", "WLD/USDT", "WOO/USDT",
 "XAI/USDT", "XCN/USDT", "XEM/USDT", "XLM/USDT", "XMR/USDT", "XRP/USDT", "XTZ/USDT", "XVG/USDT", "XVS/USDT", "YFI/USDT", "YGG/USDT", "ZEC/USDT", "ZEN/USDT", "ZEREBRO/USDT", "ZETA/USDT",
 "ZIL/USDT", "ZRO/USDT", "ZRX/USDT"],

    "satelite": ["1000BONK/USDT", "1000FLOKI/USDT", "1000LUNC/USDT", "1000SHIB/USDT", "AGIX/USDT", "ALICE/USDT", "AR/USDT", "ARKM/USDT", "AXS/USDT", "BCH/USDT", "BLUR/USDT",
 "C98/USDT", "CAKE/USDT", "CHZ/USDT", "COS/USDT", "COW/USDT", "CRV/USDT", "DYDX/USDT", "EGLD/USDT", "ENJ/USDT", "FARTCOIN/USDT", "FLOW/USDT", "FTM/USDT", "GALA/USDT", "GMX/USDT", "ICP/USDT",
 "IMX/USDT", "IOST/USDT", "IP/USDT", "JASMY/USDT", "KAVA/USDT", "KLAY/USDT", "LDO/USDT", "LUNA2/USDT", "MANA/USDT", "MASK/USDT", "MINA/USDT", "MOVR/USDT", "MTL/USDT", "OCEAN/USDT", "ONE/USDT",
 "PIXEL/USDT", "QTUM/USDT", "RAY/USDT", "SCRT/USDT", "SFP/USDT", "STMX/USDT", "VIC/USDT", "WAVES/USDT", "XEM/USDT"]
}

PARAMETROS_GRUPO = {
  "core": {
    "volumen_min_24h": 3_000_000,
    "score_min": 35,
    "roi_min": 1.0,
    "spread_max": 0.20
  },
  "satelite": {
    "volumen_min_24h": 8_000_000,
    "score_min": 40,
    "roi_min": 1.5,
    "spread_max": 0.15
  }
}

MATRIZ_SCORE = {
    "tendencia": {
        "ema_crossover": {"LONG": 3.0, "SHORT": -2.4},                      # ↑ más importante
        "estructura_alcista": {"SHORT": -1.8},                              # mantiene fuerza de penalización
        "validacion_multiframe": {"LONG": 1.5, "SHORT": 1.5},               # ↑ más relevante
        "tendencia_alcista_corto_plazo": {"LONG": 2.25},                    # ↑ más determinante
        "tendencia_bajista_corto_plazo": {"SHORT": 2.25},                   # ↑ también clave para short
        "impulso_alcista": {"LONG": 1.1},                                   # ↑ tendencia con momentum
        "impulso_bajista": {"SHORT": 1.1},                                  # idem
    },
    "momentum": {
        "adx_fuerte": {"LONG": 1.5, "SHORT": 1.5},                     # ↑ alta convicción
        "adx_debil": {"LONG": 0.75, "SHORT": 0.75},                   # ↑ débil pero válido
        "rsi_favorable_alto": {"LONG": 1.1, "SHORT": 1.1},             # ↑ buen empuje
        "rsi_favorable_bajo": {"LONG": 0.6, "SHORT": 0.6},             # ↑ momentum inicial
        "falsa_continuacion_en_long": {"LONG": -1.2},                 # penaliza setups flojos
        "rsi_bajando_en_short": {"SHORT": 0.75},                      # ↑ acompaña short
        "long_con_rsi_sobrecompra": {"LONG": -0.9},                   # penaliza entrada forzada
    },
    "volumen": {
        "volumen_confirmacion": {"LONG": 0.375, "SHORT": 0.375},         # ↑ ligera mejora
        "volumen_bajo": {"LONG": -0.22},                                 # penalización suave
        "short_con_volumen_debil": {"SHORT": -0.22},                     # igual
    },
    "velas": {
        "vela_fuerte": {"LONG": 0.8, "SHORT": 0.8},
        "vela_sin_rango": {"LONG": -0.6, "SHORT": -0.6},
        "vela_indecisa": {"LONG": -0.5, "SHORT": -0.5},
        "rechazo_superior_en_long": {"LONG": -0.4},
        "rechazo_inferior_en_short": {"SHORT": -0.4},
        "short_contra_vela_alcista_con_volumen": {"SHORT": -0.9},
        "presion_vendedora_reciente": {"SHORT": 0.5},
    },
    "indicadores_clasicos": {
        "macd_confirmation": {"LONG": 1.5, "SHORT": 1.5},       # ↑ Confirmación técnica fuerte
        "bollinger_entrada": {"LONG": 1.5, "SHORT": 1.5},       # ↑ Señales de reversión o breakout
        "heikin_ashi": {"LONG": 0.7, "SHORT": 0.7},             # ↑ Apoyo de tendencia visual
    },
    "velas_avanzadas": {
        "martillo": {"LONG": 0.6},
        "envolvente_alcista": {"SHORT": -0.8},
        "vela_fuerte_alcista": {"LONG": 0.4},
    },
    "rupturas_y_acumulacion": {
        "rompimiento_resistencia": {"LONG": 1.5},                  # ↑ leve, buena validación técnica
        "rompimiento_consolidacion": {"LONG": 0.9, "SHORT": 0.9},  # ↑ confirmación de breakout
    },
    "riesgos_de_agotamiento": {
        "fomo_entrada": {"LONG": -0.9},
        "agotamiento_alcista": {"LONG": -0.6, "SHORT": -0.6},
        "sin_pullback_previo": {"LONG": -0.4},
        "extension_alcista": {"LONG": -0.35},
        "velas_verdes_excesivas": {"LONG": -0.35},
    },
    "rechazos_y_sombras": {
        "rechazo_visible": {"LONG": -0.5},
        "sombra_inferior_larga": {"SHORT": -0.5},
        "rechazo_rsi_sobrecompra": {"SHORT": 0.4},
        "rechazos_multiples": {"LONG": -2.5, "SHORT": -2.5}
    },
    "divergencias_y_cruces": {
        "divergencia_oculta": {"SHORT": -0.4},
        "rsi_cruce_50": {"LONG": 0.4},
    },
    "estructura_mercado": {
        "short_en_estructura_alcista": {"SHORT": -1.5},
        "short_contra_estructura_alcista_fuerte": {"SHORT": -2.5},
        "agotamiento_alcista_con_volumen_debil": {"SHORT": 0.3},
        "caida_agresiva_con_confirmacion": {"SHORT": 1.0},
    },
    "soportes_y_resistencias": {
        "resistencia_cerca": {"LONG": -0.5},
        "soporte_cerca": {"SHORT": -0.5},
        "short_en_soporte": {"SHORT": -0.5},
        "resistencia_con_rsi_alto": {"LONG": -0.4},
        "short_sobre_soporte_con_rechazo": {"SHORT": -0.5},
        "short_post_rompimiento_resistencia": {"SHORT": -0.6},
    },
    "breakouts_y_acumulacion": {
        "breakout_con_acumulacion": {"LONG": 0.7, "SHORT": 0.7},
        "ruptura_con_cierre_fuera": {"LONG": 0.3, "SHORT": 0.3},
    },
    "volatilidad": {
        "adx_decreciente": {"LONG": -0.3, "SHORT": -0.3},
        "atr_decreciente": {"LONG": -0.3, "SHORT": -0.3},
        "volatilidad_disparada": {"LONG": -0.3, "SHORT": -0.3},
        "baja_volatilidad": {"LONG": -0.3, "SHORT": -0.3},
        "spike_inesperado": {"LONG": -0.5, "SHORT": -0.3},
    },
    "consolidacion_rango": {
        "consolidacion": {"LONG": -0.5, "SHORT": -0.6},
        "rango_previo_bajo": {"LONG": -0.3, "SHORT": -0.3},
    },
    "macro_estructura": {
        "multiframe_contrario": {"LONG": -0.6, "SHORT": -0.6},
        "estructura_multiframe_alcista_1h": {"SHORT": -0.4},
        "estructura_multiframe_alcista_4h": {"SHORT": -0.4},
    },
    "riesgos_operativos": {
        "sin_volumen_confirmacion": {"LONG": -0.3, "SHORT": -0.3},                 # de -0.4
        "contradiccion_rsi_macd": {"LONG": -0.3, "SHORT": -0.3},                   # de -0.4
        "entrada_post_explosion_volatilidad": {"LONG": -0.375, "SHORT": -0.375},  # de -0.5
    },
    "volumen_engañoso": {
        "volumen_anomalo": {"LONG": -0.3, "SHORT": -0.3},                      # de -0.4
        "volumen_en_vela_verde": {"SHORT": -0.45},                            # de -0.6
        "acumulacion_volumen_alcista": {"SHORT": -0.45},                      # de -0.6
        "ruptura_sin_volumen": {"LONG": -0.375},                              # de -0.5
        "short_sin_volumen_de_venta": {"SHORT": -0.3},                        # de -0.4
    },
    "velas_conflictivas": {
        "sombra_opuesta": {"LONG": -0.225, "SHORT": -0.225},          # de -0.3
        "mecha_falsa_ruptura": {"LONG": -0.225, "SHORT": -0.225},     # de -0.3
        "vela_en_congestion": {"LONG": -0.15},                        # de -0.2
        "vela_sin_rechazo_short": {"SHORT": -2.5},              # de -0.3
        "vela_impulsiva": {"LONG": 5.0, "SHORT": 5.0},
        "vela_baja": {"LONG": -1.5, "SHORT": -1.5}
    },
    "divergencias_y_reversiones": {
        "divergencia_positiva": {"SHORT": -0.4},
        "reversion_fallida": {"LONG": -0.3, "SHORT": -0.3},
        "rsi_rebote_short": {"SHORT": -0.4},
    },
    "rebotes_y_confluencias": {
        "rebote_ema_close": 0.5,                          # de 0.4 → 0.5
        "rebote_vela_fuerte": 0.5,                        # de 0.4 → 0.5
        "rebote_volumen": 0.375,                          # de 0.3 → 0.375
        "rebote_sobre_ema": {"LONG": 0.375},              # de 0.3 → 0.375
        "rebote_en_soporte": {"LONG": 0.5},               # de 0.4 → 0.5
        "rebote_sobre_ema21": {"LONG": 0.625, "SHORT": 0.625},  # de 0.5 → 0.625
    },
    "breakouts_confirmados": {
        "rompimiento_con_volumen_fuerte": {"LONG": 0.4, "SHORT": 0.4},
    },
    "pullbacks": {
        "pullback_rompe": {"LONG": 0.5},
    },
    "cruces_y_confirmaciones": {
        "ema_cruce_prev": {"LONG": 0.3, "SHORT": 0.3},
        "confluencia_tecnica": {"LONG": 0.4, "SHORT": 0.4},
        "cruce_ema_alcista_en_short": {"SHORT": -0.6},
        "falta_confirmacion_multiframe": {"LONG": -1.0},
        "confirmacion_bajista_ema": {"SHORT": 0.3},
        "ema_bajista_y_rsi_bajo": {"SHORT": 0.3},
        "macd_contra_short": {"SHORT": -0.3},
    },
    "conviccion": {
        "conviccion_alta": {"LONG": 0.5},
    },
    "riesgos_timing": {
        "entrada_tardia_long_baja": {"LONG": -0.5},
        "entrada_tardia_long_alta": {"LONG": -0.8},
        "entrada_tardia_short": {"SHORT": -0.6},
        "entrada_post_rebote": {"LONG": -0.4, "SHORT": -0.4},
        "long_sin_retroceso": {"LONG": -0.6},
        "long_post_spike_rechazo": {"LONG": -6}
    },
    "alejamiento_ema": {
        "distancia_ema21": {"LONG": -0.4, "SHORT": -0.4},
        "sobreextension_ema21_long": {"LONG": -0.4},
    },
    "zona_estructural_deficiente": {
        "zona_sin_rango": {"LONG": -0.2, "SHORT": -0.2},
        "estructura_incompleta": {"LONG": -0.4, "SHORT": -0.4},
        "zona_ordenes_rechazo": {"LONG": -0.4, "SHORT": -0.4},
    },
    "rebote_post_spike": {
        "short_post_spike": {"SHORT": -0.3},
    },
    "debilidad_estructural": {
        "incongruencia_tecnica": {"LONG": -0.5},
    },
    "reversiones_neutras": {
        "reversion_neutra_rsi": {"LONG": 0.5, "SHORT": 0.5},
        "rebote_higher_low": {"LONG": 0.5, "SHORT": 0.5},
        "rebote_soporte_ascendente": {"LONG": 0.5},
    },
    "rebotes_multiframe": {
        "long_con_bajada_en_h1": {"LONG": -0.4},
    },
    "condiciones_debilidad": {
        "micro_rango": {"LONG": -0.375},                          # de -0.5
        "volatilidad_irregular": {"LONG": -0.3, "SHORT": -0.3},   # de -0.4
    },
    "zona_conflictiva": {
        "zona_congestion": {"LONG": -0.3},    # de -0.4 → -0.3
    },
    "fakeouts": {
        "ruptura_sin_volumen": {"LONG": -5, "SHORT": -5},
        "posible_fakeout": {"LONG": -5, "SHORT": -5},
        "rechazo_post_rompimiento": {"LONG": -3, "SHORT": -3},
        "rebote_con_volumen": {"LONG": -3, "SHORT": -3},
    },
    "zona_peligrosa": {
        "short_sobre_soporte": {"SHORT": -0.6}
    },
    "sobreventa_extrema": {
        "short_rsi30_dist_ema": {"SHORT": -3.0},
        "short_rebote_bb": {"SHORT": -1.5},
        "short_adx60_rsi35": {"SHORT": -2.0}
    },
}


# === Configuración modelo ML (XGBoost) ===
ML_MODEL_PATH = os.path.join("models", "gpu_xgb_2021_2025_gpu", "model_meta.json")
ML_FEATURES_PATH = os.path.join("models", "gpu_xgb_2021_2025_gpu", "features_list.json")
ML_THRESHOLD_PATH = os.path.join("models", "gpu_xgb_2021_2025_gpu", "threshold_meta.json")

# Umbral mínimo de probabilidad para aceptar una señal según el modelo
ML_MIN_PROB = 0.0

# Control de uso de estrategia dinámica
usar_score_dinamico = True

MODO_EJECUCION = "sim"
PARAMETROS["usar_score_por_capas"] = True