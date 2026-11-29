"""Métricas de la sección 3.7 y benchmark con costos, contra cifras calculadas a mano."""
import numpy as np
import pandas as pd

import evaluate

INICIO = pd.Timestamp("2024-01-01")
UN_ANIO = pd.Timedelta(days=evaluate.DIAS_POR_ANIO)


def curva(valores) -> pd.Series:
    """Curva de capital con una barra por hora."""
    return pd.Series(valores, index=pd.date_range(INICIO, periods=len(valores), freq="h"), dtype=float)


def test_comprar_y_mantener_paga_entrada_y_salida_y_cuadra_con_su_bitacora():
    # A mano, con 0.125 % por lado: (1 - 0.00125)^2 * 121 / 100 - 1 = 0.206976890625.
    precios = curva([100.0, 110.0, 121.0])
    capital = evaluate.comprar_y_mantener(precios)
    assert capital.iloc[0] == 1.0  # el primer valor es el capital antes de comprar
    assert np.isclose(evaluate.retorno_total(capital), 0.206976890625)
    bitacora = evaluate.bitacora_comprar_y_mantener(precios)
    assert np.isclose(bitacora["pnl_neto"].iloc[0], capital.iloc[-1] - 1)


def test_maximo_drawdown_y_calmar():
    assert np.isclose(evaluate.maximo_drawdown(curva([100.0, 120.0, 90.0, 130.0, 117.0])), -0.25)  # de 120 a 90
    assert np.isnan(evaluate.calmar(curva([1.0, 1.1, 1.2])))  # sin caídas no hay Calmar


def test_la_anualizacion_cuenta_las_horas_que_faltan():
    # Barras a las 0, 1 y 3 horas: 2 rendimientos en 3 horas, es decir 2 / (3 / 8,766) = 5,844 por año.
    indice = pd.DatetimeIndex([INICIO, INICIO + pd.Timedelta(hours=1), INICIO + pd.Timedelta(hours=3)])
    capital = pd.Series([1.0, 1.01, 1.0], index=indice)
    assert np.isclose(evaluate.periodos_por_anio(capital), 5_844)


def test_sharpe_anualizado_y_siempre_plano():
    capital = curva(np.cumprod([1.0, 1.01, 0.995, 1.01, 0.995]))
    r = capital.pct_change().dropna()
    assert np.isclose(evaluate.sharpe(capital), r.mean() / r.std() * np.sqrt(24 * 365.25))
    assert np.isnan(evaluate.sharpe(curva([1.0, 1.0, 1.0])))  # siempre plano: la curva no se mueve


def test_alfa_es_la_diferencia_de_retornos_anualizados():
    # En un año calendario exacto el retorno anualizado es el total: 10 % - 25 % = -15 %.
    indice = pd.DatetimeIndex([INICIO, INICIO + UN_ANIO])
    agente, benchmark = pd.Series([1.0, 1.10], index=indice), pd.Series([1.0, 1.25], index=indice)
    assert np.isclose(evaluate.alfa(agente, benchmark), -0.15)


def test_metricas_de_operaciones():
    # Dos operaciones de 10 y 30 horas, una gana y otra pierde. Monto operado: 1 * (50 + 60) + 2 * (40 + 35)
    # = 260 en un año con capital promedio de 100, así que la rotación anual es 2.6.
    bitacora = pd.DataFrame({
        "entrada": [INICIO, INICIO + pd.Timedelta(hours=20)],
        "salida": [INICIO + pd.Timedelta(hours=10), INICIO + pd.Timedelta(hours=50)],
        "tamano": [1.0, 2.0], "precio_entrada": [50.0, 40.0], "precio_salida": [60.0, 35.0], "pnl_neto": [9.8, -10.2],
    })
    capital = pd.Series([100.0, 100.0], index=[INICIO, INICIO + UN_ANIO])
    resultado = evaluate.metricas_operaciones(bitacora, capital)
    assert resultado["operaciones"] == 2 and resultado["hit_rate"] == 0.5
    assert resultado["duracion_promedio_h"] == 20
    assert np.isclose(resultado["rotacion_anual"], 2.6)
    sin_operaciones = evaluate.metricas_operaciones(bitacora.iloc[0:0], capital)
    assert sin_operaciones["rotacion_anual"] == 0 and np.isnan(sin_operaciones["hit_rate"])
