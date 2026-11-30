# Lab04_MyST_Equipo7 — Agente de Reinforcement Learning para operar BTCUSDT

Microestructuras y Sistemas de Trading · ITESO · Módulo 4 (Reinforcement Learning)

## Integrantes

| Integrante | Usuario de GitHub | Responsabilidades principales |
|---|---|---|
| Jerónimo Rojas Alvarado | [@JeroAlva7](https://github.com/JeroAlva7) | Datos y variables causales, entorno Gymnasium, función de contribución, pruebas |
| Raúl Zanatta Casas | [@rzanatta0](https://github.com/rzanatta0) | Entrenamiento con Stable-Baselines3, evaluación, benchmarks y gráficas |

Ambos integrantes participan en el reporte, la presentación y la revisión cruzada del código.

## Nivel de alcance

Alcance completo: se implementan todos los componentes que exigen los lineamientos.

- Formulación completa del problema en el marco de Powell (sección 3.2) y cierre de posiciones semi-Markov
  con resolución intrabarra explícita (sección 3.3).
- Función de contribución con costos de 0.125 % por lado (sección 3.4).
- Entrenamiento con Stable-Baselines3: DQN como algoritmo principal y PPO como segundo algoritmo, con varias
  semillas por fold (sección 3.5).
- Protocolo walk-forward de cuatro folds con un modelo por fold (sección 3.6), benchmarks y métricas
  (sección 3.7), artefactos obligatorios (sección 3.8) y las cuatro pruebas obligatorias de pytest (sección
  3.11), entre 28 pruebas en total.
- Ablación por familias de variables; sensibilidad a la resolución intrabarra, al retraso de una barra y a los
  costos (sin costos y con el doble); y respuesta a las preguntas de análisis (apartado 4).
- Animación interactiva del agente en cada periodo de prueba, armada con `render()` del entorno, como en los
  entornos de Gymnasium.

## Descripción

Agente de reinforcement learning que opera BTCUSDT con barras horarias. El trabajo se centra en el diseño
del entorno: la formulación del problema de decisión secuencial en el marco de Powell, el estado, la función
de contribución y un simulador con costos de 0.125 % por lado. El aprendizaje usa Stable-Baselines3 y la
evaluación sigue un protocolo walk-forward de cuatro folds con ventana expansiva.

## Diseño del entorno

El detalle y las alternativas descartadas están en `docs/reporte.pdf` y en el docstring de `code/env.py`.

- **Decisiones (semi-Markov):** plano, largo o corto, con todo el capital y sin apalancamiento. En plano el
  agente decide cada hora; con una posición abierta decide cada 24 horas, y repetir la dirección la mantiene
  sin pagar costos.
- **Cierre:** stop-loss y take-profit a ±2 desviaciones esperadas de 24 horas (sigma EWMA × √24). Si una
  barra toca ambos, se supone que el stop fue primero; si abre más allá de una barrera, se llena a la apertura.
- **Ejecución:** decide al cierre de la barra t y llena en la apertura de t+1, con 0.125 % por lado.
- **Estado:** físico (posición, rendimiento abierto, tiempo en posición, drawdown), información (12 variables
  de mercado) y creencia (sigma EWMA y estadístico t de la tendencia).
- **Contribución:** log del capital al final de cada intervalo de decisión entre el del inicio, con costos.
- **Episodio:** ventanas de 30 días con inicio aleatorio al entrenar y el periodo completo al validar y
  probar; termina antes si el capital cae a la mitad.

## Resultados principales

En los cuatro periodos de prueba (2023, 2024, 2025 y enero a abril de 2026), todos con 0.125 % por lado. En DQN
y PPO cada fold promedia las 3 semillas; entre paréntesis va la desviación estándar entre folds.

| Estrategia | Retorno total medio | Sharpe medio | Máximo drawdown medio |
|---|---|---|---|
| DQN (algoritmo principal) | −20.3 % (17.8 %) | −0.77 (0.75) | −38.2 % |
| PPO | −19.0 % (26.9 %) | −0.25 (0.95) | −43.4 % |
| Comprar y mantener BTC | +64.2 % (85.8 %) | 0.94 (1.37) | −31.1 % |
| Indexar al S&P 500 | +16.9 % (9.0 %) | 1.32 (0.44) | −11.7 % |
| Aleatorio | −43.0 % (14.8 %) | −1.75 (0.55) | −48.9 % |
| Siempre largo | +21.3 % (49.2 %) | 0.35 (1.11) | −38.3 % |
| Siempre plano | 0.0 % | — | 0.0 % |

- **No hay ventaja.** Ningún agente supera a los benchmarks después de costos. Sin costos, el retorno medio sería
  +1.9 % (DQN) y −3.2 % (PPO): con una rotación de 250 y 222 veces el capital al año, el resultado mide sobre todo
  el costo de operar.
- **No es un artefacto de supuestos favorables.** Con el doble de costo, el retorno medio baja 11.3 pp (DQN) y
  14.7 pp (PPO); con una barra de retraso en los datos, el Sharpe medio cambia −0.13 y +0.03, menos que la
  desviación entre semillas; y en las 2,303 operaciones de prueba ninguna barra tocó las dos barreras, así que la
  regla intrabarra no cambia nada.
- El análisis completo y las respuestas a las preguntas están en `docs/reporte.pdf`, el recorrido del código en
  `docs/walkthrough.pdf` y la presentación en `docs/presentacion.pdf`. Las cifras salen de
  `artifacts/metrics_summary.csv` y `artifacts/sensitivity_summary.csv`.

## Estructura del repositorio

```
Lab04_MyST_Equipo7/
├── README.md
├── requirements.txt     # dependencias con versiones fijadas
├── .gitignore
├── main.py              # punto de entrada único del pipeline
├── code/
│   ├── data.py          # carga, variables causales, normalización
│   ├── env.py           # entorno Gymnasium
│   ├── reward.py        # funciones de contribución
│   ├── train.py         # entrenamiento SB3 por fold y semilla
│   ├── evaluate.py      # métricas, benchmarks, bitácora
│   └── plots.py         # figuras
├── data/raw/            # datos de entrada (CSV de BTCUSDT horario)
├── artifacts/           # artefactos generados por main.py
├── tests/               # pruebas con pytest
└── docs/                # reporte, walkthrough y presentación en PDF
```

La carpeta `data/` no forma parte de la estructura mínima de los lineamientos; se incluye para que el
pipeline corra con un solo comando, sin descargas manuales.

## Instalación

Requiere Python 3.12 o 3.13 (se probó con 3.12 en Windows y con 3.13 en macOS).

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned   # permite activar el entorno en esta ventana
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS o Linux:

```bash
python3.12 -m venv .venv          # o python3.13
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducción

```powershell
python main.py
pytest
```

`main.py` corre por etapas y escribe los artefactos en `artifacts/`:

1. Datos y análisis exploratorio (menos de un minuto): `btcusdt_eda.pdf` y `feature_analysis_fold_k.csv`.
2. Búsqueda de hiperparámetros en validación: entrena 96 modelos de 100 mil pasos (4 folds, DQN y PPO,
   4 configuraciones, 3 semillas), un fold por proceso, y escribe `validation_results_fold_k.csv`. Tardó 43
   minutos en una laptop con Windows y 8 hilos.
3. Evaluación en prueba de la configuración elegida de cada algoritmo, con sus 3 semillas, contra las líneas
   base y los dos benchmarks: `trade_log_fold_k.csv`, `training_curves_fold_k.png`,
   `equity_curves_test_fold_k.png` y `metrics_summary.csv`.
4. Análisis de operaciones en prueba del algoritmo principal con la semilla del proyecto (sección 3.9):
   `worst_trades_test.csv` (las tres operaciones con mayor pérdida y el estado al entrar),
   `worst_drawdown_test.png` (precio y acciones del agente en su peor drawdown) y `correlation_btc_test.csv`.
5. Experimentos: ablación por familias de variables con el algoritmo principal (60 modelos más: 5 familias,
   4 folds, 3 semillas) y sensibilidades, que evalúan los modelos ya entrenados sin reentrenarlos: la regla
   intrabarra contraria, un retraso de una barra en los datos, sin costos (el resultado bruto) y con el doble
   de costo (0.25 % por lado, como un deslizamiento de otro 0.125 %). Escribe `ablation_results.csv`,
   `ablation_summary.csv`, `sensitivity_results.csv` y `sensitivity_summary.csv`.
6. Animación del agente principal recorriendo cada periodo de prueba (unos minutos):
   `agent_animation_test_fold_k.html` y `agent_animation_test_fold_4.gif` (ver «Animación del agente»).

Los modelos se guardan en `models/`, que no se sube al repositorio. Si `main.py` se vuelve a correr, los
modelos con la misma configuración se cargan en vez de entrenarse otra vez y todo el pipeline tarda unos
minutos; para reentrenar todo se borra `models/`. Desde un clon limpio se entrena todo: en esa misma laptop
tarda unos 80 minutos (43 de la búsqueda, 24 de la ablación y 11 de las animaciones) si no está ocupada con
otros programas, y puede tardar el doble si lo está.

### Reproducibilidad entre computadoras

Con la misma semilla, `main.py` da exactamente los mismos resultados en la misma computadora: lo comprobamos
desde un clon limpio, que volvió a entrenar los 156 modelos, y todas las cifras de `artifacts/` salieron
iguales (solo cambió la columna de segundos de `validation_results`). En otra
computadora (otro sistema operativo o procesador) los datos, el entorno, las líneas base, los benchmarks y el
análisis exploratorio salen iguales (a lo más cambia el decimal 15), pero los modelos no: PyTorch usa en cada
procesador librerías de álgebra lineal que suman en distinto orden, así que los pesos difieren en los últimos
decimales. En reinforcement learning esa diferencia crece, porque basta con que dos acciones casi empaten para
que el agente elija otra, recorra otra trayectoria y aprenda de otros datos. Al correr el pipeline en Windows y
en macOS cambiaron la configuración elegida en tres de los cuatro folds y el Sharpe medio de prueba en cerca de
una décima, mucho menos que la desviación del Sharpe entre semillas en la misma computadora (0.68 en DQN y 0.62
en PPO, en promedio por fold); las conclusiones fueron las mismas. Los artefactos de `artifacts/` salen todos
de una misma corrida, la de Windows.

| Prueba, media de los 4 folds | Windows (artefactos del repositorio) | macOS |
|---|---|---|
| DQN: retorno total y Sharpe | −20.3 % y −0.77 | −14.4 % y −0.66 |
| PPO: retorno total y Sharpe | −19.0 % y −0.25 | −22.3 % y −0.38 |
| Comprar y mantener BTC e indexar al S&P 500 | +64.2 % y +16.9 % | +64.2 % y +16.9 % |

En las dos computadoras ningún agente supera a los benchmarks.

## Animación del agente

Como el agente que cruza el lago en FrozenLake, la animación sigue al agente principal (DQN con la
configuración elegida y la semilla 42, el mismo de `trade_log_fold_k.csv`) desde el origen, con 10,000 USDT
al inicio de la prueba, hasta el destino, el final del periodo, o hasta la ruina si antes el capital cae a
la mitad. Cada cuadro es `env.render()` del entorno creado con `render_mode="rgb_array"`:

- Arriba, el precio de los últimos 10 días con las horas en largo (azul) y en corto (bermellón), las
  entradas, las salidas y, si hay una posición abierta, su stop-loss y su take-profit hasta la revisión.
- Abajo, el capital del agente contra comprar y mantener BTC e indexar al S&P 500 desde el origen.
- A la derecha, la última decisión, lo que pasó después, el resultado y los costos pagados hasta ese momento.

![Animación del agente DQN en la prueba del fold 4](artifacts/agent_animation_test_fold_4.gif)

Las versiones interactivas, una por fold, están en `artifacts/agent_animation_test_fold_k.html`: se abren
en el navegador sin internet y tienen botones para reproducir, pausar, avanzar cuadro por cuadro y saltar a
cualquier fecha.

## Datos

- `data/raw/Binance_BTCUSDT_1h.csv`: archivo publicado en Canvas (fuente: CryptoDataDownload, Binance) con
  barras horarias OHLCV de BTCUSDT del 2017-08-17 04:00 al 2026-04-26 23:00.
- `data/raw/sp500_diario.csv`: cierres diarios del índice S&P 500 (^GSPC, Yahoo Finance mediante yfinance)
  del 2017-08-01 al 2026-04-27. Se usan solo para el benchmark de indexar al S&P 500 y nunca entran al
  estado del agente. ^GSPC es un índice de precio, así que el benchmark no incluye dividendos.

## Uso de herramientas de IA

Se usó Claude (Anthropic) como asistente, conforme a la política de la sección 6 de los lineamientos:

- Lectura de los lineamientos y la rúbrica, y planeación del trabajo entre los integrantes.
- Propuesta del código de `data.py` (limpieza, variables causales, normalización y análisis exploratorio),
  `env.py`, `reward.py`, `plots.py` y `main.py`, y revisión de `evaluate.py` y `train.py`, incluida la
  comparación de los buffers semi-Markov con el código fuente de Stable-Baselines3 2.9.2.
- Propuesta de las pruebas de `tests/`, con las operaciones de referencia calculadas a mano.
- Cálculos de apoyo para las decisiones de diseño: frecuencia de salidas por stop y take-profit con barreras
  fijas y escaladas por volatilidad, y el costo de cerrar y reabrir cada 24 horas.
- Propuesta del `render()` del entorno, de la animación del agente y de los escenarios de costos de las
  sensibilidades.
- Redacción y diseño del reporte, el walkthrough y la presentación de `docs/`, con las cifras calculadas de los
  artefactos, y revisión del repositorio contra los lineamientos y la rúbrica.

Las decisiones de diseño del entorno (acciones, revisión a las 24 horas, barreras y episodio) las tomó el
equipo con las cifras del análisis exploratorio. El código se ejecutó en las computadoras de los integrantes
y se validó con las pruebas de `tests/` y con los datos; las cifras del reporte salen de los artefactos que
genera `main.py`. Los dos integrantes revisaron el código y pueden explicar cualquier parte de él.
