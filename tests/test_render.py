"""El render de Gymnasium dibuja el estado sin cambiar la dinámica, y la animación se escribe completa."""
import numpy as np
import pytest

import data
import plots
from env import EntornoTrading


@pytest.fixture(scope="module")
def prueba():
    return data.preparar_fold(data.cargar_datos()[0], 1)[0]["prueba"]


def recorrer(parte, render_mode, pasos=300):
    """Una política aleatoria con semilla fija; con render_mode también dibuja algunos cuadros."""
    entorno = EntornoTrading(parte, inicio_aleatorio=False, render_mode=render_mode)
    entorno.reset(seed=data.SEMILLA)
    entorno.action_space.seed(data.SEMILLA)
    imagenes = []
    for paso in range(pasos):
        entorno.step(entorno.action_space.sample())
        if render_mode and paso % 100 == 0:
            imagenes.append(entorno.render())
    return entorno, imagenes


def test_render_devuelve_una_imagen_y_no_cambia_la_dinamica(prueba):
    sin_render, _ = recorrer(prueba, None)
    con_render, imagenes = recorrer(prueba, "rgb_array")
    assert all(imagen.shape == (560, 1000, 3) and imagen.dtype == np.uint8 for imagen in imagenes)
    assert sin_render.capital == con_render.capital
    assert sin_render.bitacora_df().equals(con_render.bitacora_df())
    with pytest.warns(UserWarning):  # sin render_mode no dibuja y avisa, como en Gymnasium
        assert sin_render.render() is None


def test_animacion_escribe_el_html_y_el_gif(prueba, tmp_path):
    entorno = EntornoTrading(prueba, inicio_aleatorio=False, render_mode="rgb_array")
    rutas = plots.animacion_agente(entorno, lambda obs: 0, "Siempre plano", "Prueba de la animación",
                                   tmp_path / "animacion.html", tmp_path / "animacion.gif", cuadros=4)
    html = rutas[0].read_text(encoding="utf-8")
    cuadros = html.count("data:image/")
    assert 4 <= cuadros <= 6  # el origen, unos 4 cuadros intermedios y el destino
    assert "Siempre plano" in html and rutas[1].stat().st_size > 0
