"""Punto de entrada único del pipeline del Lab 04.

Uso:
    python main.py

Etapas:
    1. Datos: carga y limpieza, variables causales, folds y normalización (code/data.py), y
       análisis exploratorio: artifacts/btcusdt_eda.pdf y artifacts/feature_analysis_fold_k.csv.
    2. Entrenamiento y búsqueda de hiperparámetros en validación, por fold y semilla, con DQN y
       PPO sobre el entorno validado con check_env (code/train.py, code/env.py, code/reward.py):
       artifacts/validation_results_fold_k.csv.
    3. Evaluación en prueba, una sola vez por fold, de la configuración elegida de cada algoritmo con
       sus tres semillas, contra las líneas base y los dos benchmarks (code/evaluate.py, code/plots.py):
       artifacts/trade_log_fold_k.csv, training_curves_fold_k.png, equity_curves_test_fold_k.png y
       metrics_summary.csv.
    4. Análisis de operaciones (sección 3.9) del algoritmo principal con la semilla del proyecto:
       artifacts/worst_trades_test.csv, worst_drawdown_test.png y correlation_btc_test.csv.
    5. Experimentos: ablación por familias de variables con el algoritmo principal (pregunta 7) y
       sensibilidad a la regla intrabarra, al retraso de una barra (pregunta 6) y a los costos (sin
       costos y con el doble, sección 3.10): artifacts/ablation_results.csv, ablation_summary.csv,
       sensitivity_results.csv y sensitivity_summary.csv.
    6. Animación del agente principal recorriendo cada periodo de prueba, del origen al destino, con
       los cuadros de env.render(): artifacts/agent_animation_test_fold_k.html (interactiva) y
       agent_animation_test_fold_4.gif.

Los modelos quedan en models/ (fuera del repositorio) y se reutilizan si ya existen con la misma
configuración, así volver a correr main.py no repite el entrenamiento. Desde un clon limpio se
entrena todo.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent
# code/ no es un paquete de Python porque "code" ya es un módulo de la librería estándar.
# Por eso se agrega la carpeta al path y los módulos se importan por su nombre (import data, import env, ...).
sys.path.insert(0, str(RAIZ / "code"))

import data  # noqa: E402  (los módulos de code/ se importan después de agregar la carpeta al path)
import evaluate  # noqa: E402
import plots  # noqa: E402
import train  # noqa: E402
from env import CAPITAL_INICIAL, EntornoTrading  # noqa: E402


def etapa_eda(datos: pd.DataFrame, reporte: dict) -> None:
    """Análisis exploratorio y análisis de variables, solo con el entrenamiento de cada fold (sección 3.8)."""
    resumen = data.resumen_eda(datos)
    analisis = {fold: data.analisis_variables(datos, fold) for fold in data.FOLDS}
    for fold, tabla in analisis.items():
        ruta = data.guardar_analisis_variables(tabla, fold, evaluate.RUTA_ARTEFACTOS)
        print(f"   {ruta.relative_to(RAIZ)}")
    ruta = plots.pdf_eda(datos, reporte, resumen, analisis, evaluate.COSTO_POR_LADO,
                         evaluate.RUTA_ARTEFACTOS / "btcusdt_eda.pdf")
    print(f"   {ruta.relative_to(RAIZ)}")


def etapa_validacion(datos: pd.DataFrame) -> dict[int, dict[str, int]]:
    """Búsqueda de hiperparámetros en validación de cada fold (sección 3.5).

    Entrena cada configuración de train.REJILLA con cada semilla de train.SEMILLAS, la evalúa en
    validación contra los dos benchmarks y guarda artifacts/validation_results_fold_k.csv.
    Cada fold corre en su propio proceso: los folds no comparten nada y cada corrida tiene su
    semilla, así que el resultado es el mismo que en serie. Devuelve la configuración elegida de
    cada algoritmo por fold (mayor Sharpe medio).
    """
    cierres_sp500 = evaluate.cargar_sp500()
    procesos = min(len(data.FOLDS), max(1, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        por_fold = dict(zip(data.FOLDS, grupo.map(train.busqueda_en_fold, repeat(datos), data.FOLDS,
                                                  repeat(cierres_sp500))))
    elegidas = {}
    for fold, resultados in por_fold.items():
        ruta = train.guardar_resultados_validacion(resultados, fold)
        elegidas[fold] = train.mejor_configuracion(resultados)
        print(f"   {ruta.relative_to(RAIZ)}: configuraciones elegidas {elegidas[fold]}", flush=True)
    return elegidas


def etapa_prueba(datos: pd.DataFrame, elegidas: dict[int, dict[str, int]]) -> pd.DataFrame:
    """Evaluación en prueba de la configuración elegida en validación, una sola vez por fold (3.6 a 3.8).

    Cada algoritmo se evalúa con sus tres semillas y en la tabla entra el promedio entre semillas, más
    la desviación del Sharpe entre semillas. La bitácora de cada fold es la del algoritmo principal con
    la semilla del proyecto. Las líneas base y los benchmarks pagan los mismos costos.
    """
    cierres_sp500 = evaluate.cargar_sp500()
    resultados: dict[str, dict[int, dict[str, float]]] = {}
    for fold in data.FOLDS:
        partes, _ = data.preparar_fold(datos, fold)
        prueba = partes["prueba"]
        curvas_benchmark = evaluate.benchmarks(prueba.barras, cierres_sp500)
        curvas_agentes, monitores = {}, {}
        for algoritmo, por_semilla in train.modelos_elegidos(fold, partes, elegidas[fold]).items():
            metricas_semillas, curvas_agentes[algoritmo], monitores[algoritmo] = {}, {}, {}
            for semilla, (modelo, carpeta) in por_semilla.items():
                entorno = EntornoTrading(prueba, inicio_aleatorio=False)
                curva, bitacora = evaluate.correr_politica(entorno, train.politica_del_modelo(modelo))
                metricas_semillas[semilla] = evaluate.metricas(curva, bitacora, curvas_benchmark)
                curvas_agentes[algoritmo][semilla], monitores[algoritmo][semilla] = curva, train.leer_monitor(carpeta)
                if algoritmo == train.ALGORITMO_PRINCIPAL and semilla == data.SEMILLA:
                    print(f"   {evaluate.guardar_bitacora(bitacora, fold).relative_to(RAIZ)}", flush=True)
            resultados.setdefault(algoritmo, {})[fold] = evaluate.metricas_entre_semillas(metricas_semillas)
        lineas_base = evaluate.metricas_lineas_base(lambda: EntornoTrading(prueba, inicio_aleatorio=False), curvas_benchmark)
        for nombre, metricas in lineas_base.items():
            resultados.setdefault(nombre, {})[fold] = metricas
        for nombre, metricas in evaluate.metricas_benchmarks(prueba.barras, cierres_sp500).items():
            resultados.setdefault(f"benchmark_{nombre}", {})[fold] = metricas

        descripciones = {a: f"lr = {train.REJILLA[a][c]['learning_rate']:g}, gamma = {train.REJILLA[a][c]['gamma']} por hora"
                         for a, c in elegidas[fold].items()}
        entrenamiento = partes["entrenamiento"].barras.index
        periodo = f"entrenamiento del {entrenamiento[0]:%Y-%m-%d} al {entrenamiento[-1]:%Y-%m-%d}"
        fin_exploracion = train.HIPERPARAMETROS_BASE["DQN"]["exploration_fraction"] * train.PASOS
        for ruta in (plots.curvas_entrenamiento(fold, monitores, descripciones, fin_exploracion, periodo,
                                                evaluate.RUTA_ARTEFACTOS / f"training_curves_fold_{fold}.png"),
                     plots.curvas_capital_prueba(fold, curvas_agentes, curvas_benchmark, CAPITAL_INICIAL,
                                                 evaluate.RUTA_ARTEFACTOS / f"equity_curves_test_fold_{fold}.png")):
            print(f"   {ruta.relative_to(RAIZ)}", flush=True)
    tabla = evaluate.tabla_metricas(resultados)
    print(f"   {evaluate.guardar_tabla_metricas(tabla).relative_to(RAIZ)}", flush=True)
    return tabla


def etapa_operaciones(datos: pd.DataFrame, elegidas: dict[int, dict[str, int]]) -> None:
    """Análisis de operaciones en prueba (sección 3.9): el agente de artifacts/trade_log_fold_k.csv.

    Las tres operaciones con mayor pérdida de todos los folds con el estado al entrar, el periodo del
    peor drawdown con el precio y las acciones del agente, y la correlación de sus rendimientos con BTC.
    """
    variables = data.calcular_variables(datos)
    curvas, bitacoras, precios, observaciones = {}, {}, {}, {}
    for fold in data.FOLDS:
        partes, _ = data.preparar_fold(datos, fold)
        principal = {train.ALGORITMO_PRINCIPAL: elegidas[fold][train.ALGORITMO_PRINCIPAL]}
        modelos = train.modelos_elegidos(fold, partes, principal, semillas=(data.SEMILLA,))
        modelo, _ = modelos[train.ALGORITMO_PRINCIPAL][data.SEMILLA]
        entorno = EntornoTrading(partes["prueba"], inicio_aleatorio=False)
        curvas[fold], bitacoras[fold] = evaluate.correr_politica(entorno, train.politica_del_modelo(modelo))
        precios[fold], observaciones[fold] = partes["prueba"].barras["close"], partes["prueba"].observaciones
    carpeta = evaluate.RUTA_ARTEFACTOS
    rutas = [carpeta / "worst_trades_test.csv", carpeta / "correlation_btc_test.csv"]
    evaluate.peores_operaciones(bitacoras, observaciones, variables).to_csv(rutas[0], index=False)
    evaluate.correlacion_con_btc(curvas, precios, bitacoras).to_csv(rutas[1], index=False)
    periodo = evaluate.periodo_peor_drawdown(curvas)
    fold = periodo["fold"]
    posiciones = evaluate.posiciones_por_barra(bitacoras[fold], curvas[fold].index)
    rutas.append(plots.grafica_peor_drawdown(periodo, precios[fold], posiciones, bitacoras[fold], curvas[fold],
                                             carpeta / "worst_drawdown_test.png"))
    for ruta in rutas:
        print(f"   {ruta.relative_to(RAIZ)}", flush=True)


def etapa_experimentos(datos: pd.DataFrame, elegidas: dict[int, dict[str, int]]) -> None:
    """Ablación por familias y sensibilidades, un fold por proceso como en la búsqueda.

    La ablación reentrena el algoritmo principal sin cada familia (5 familias x 3 semillas por fold);
    el modelo completo y los modelos de las sensibilidades se reutilizan de la búsqueda.
    """
    cierres_sp500 = evaluate.cargar_sp500()
    folds = list(data.FOLDS)
    principales = [elegidas[fold][train.ALGORITMO_PRINCIPAL] for fold in folds]
    procesos = min(len(folds), max(1, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        ablacion = pd.concat(grupo.map(train.ablacion_en_fold, repeat(datos), folds, repeat(cierres_sp500), principales),
                             ignore_index=True)
        sensibilidad = pd.concat(grupo.map(train.sensibilidad_en_fold, repeat(datos), folds, repeat(cierres_sp500),
                                           [elegidas[fold] for fold in folds]), ignore_index=True)
    for ruta in evaluate.guardar_ablacion(ablacion) + evaluate.guardar_sensibilidad(sensibilidad):
        print(f"   {ruta.relative_to(RAIZ)}", flush=True)


def etapa_animacion(datos: pd.DataFrame, elegidas: dict[int, dict[str, int]]) -> None:
    """Animación del agente principal en prueba: un HTML interactivo por fold y un GIF del último fold.

    Es el agente de artifacts/trade_log_fold_k.csv (el algoritmo principal con la configuración elegida
    y la semilla del proyecto) con su política determinista. Cada cuadro es env.render(): la animación
    lo sigue desde el origen (10,000 USDT al inicio de la prueba) hasta el destino (el final del
    periodo), contra comprar y mantener BTC e indexar al S&P 500.
    """
    cierres_sp500 = evaluate.cargar_sp500()
    algoritmo, ultimo, carpeta = train.ALGORITMO_PRINCIPAL, max(data.FOLDS), evaluate.RUTA_ARTEFACTOS
    for fold in data.FOLDS:
        partes, _ = data.preparar_fold(datos, fold)
        prueba, config = partes["prueba"], elegidas[fold][algoritmo]
        modelos = train.modelos_elegidos(fold, partes, {algoritmo: config}, semillas=(data.SEMILLA,))
        modelo, _ = modelos[algoritmo][data.SEMILLA]
        entorno = EntornoTrading(prueba, inicio_aleatorio=False, render_mode="rgb_array")
        entorno.referencias_render = evaluate.benchmarks(prueba.barras, cierres_sp500)
        inicio, fin = prueba.barras.index[[0, -1]]
        hiperparametros = train.REJILLA[algoritmo][config]
        titulo = f"{algoritmo}, semilla {data.SEMILLA} · fold {fold} · prueba del {inicio:%Y-%m-%d} al {fin:%Y-%m-%d}"
        subtitulo = (f"El agente principal con la configuración elegida en validación (lr = "
                     f"{hiperparametros['learning_rate']:g}, gamma = {hiperparametros['gamma']} por hora), el mismo de "
                     f"trade_log_fold_{fold}.csv. Parte con 10,000 USDT, paga 0.125 % por lado y se compara con "
                     "comprar y mantener BTC y con indexar al S&P 500.")
        rutas = plots.animacion_agente(entorno, train.politica_del_modelo(modelo), titulo, subtitulo,
                                       carpeta / f"agent_animation_test_fold_{fold}.html",
                                       carpeta / f"agent_animation_test_fold_{fold}.gif" if fold == ultimo else None)
        for ruta in rutas:
            print(f"   {ruta.relative_to(RAIZ)}", flush=True)


def main() -> None:
    """Ejecuta el pipeline completo."""
    inicio = time.perf_counter()
    print("1. Datos y análisis exploratorio", flush=True)
    datos, reporte = data.cargar_datos()
    etapa_eda(datos, reporte)
    print("2. Entrenamiento y búsqueda de hiperparámetros en validación", flush=True)
    elegidas = etapa_validacion(datos)
    print("3. Evaluación en prueba", flush=True)
    etapa_prueba(datos, elegidas)
    print("4. Análisis de operaciones", flush=True)
    etapa_operaciones(datos, elegidas)
    print("5. Experimentos: ablación por familias y sensibilidades", flush=True)
    etapa_experimentos(datos, elegidas)
    print("6. Animación del agente en prueba", flush=True)
    etapa_animacion(datos, elegidas)
    print(f"Tiempo total: {time.perf_counter() - inicio:.0f} s")


if __name__ == "__main__":
    main()
