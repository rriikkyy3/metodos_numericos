import builtins

import numpy as np
import pytest

from utilidades import (
    convertir_fila,
    error_maximo,
    es_diagonal_dominante,
    imprimir_tabla,
    leer_matriz,
    leer_vector,
)


def _simular_input(monkeypatch, respuestas):
    """Reemplaza input() por una lista de respuestas; devuelve la lista de llamadas."""
    pendientes = list(respuestas)
    llamadas = []

    def input_falso(*args):
        if not pendientes:
            raise AssertionError(
                f"input() se llamo mas de {len(respuestas)} veces (respuestas previstas: {respuestas})"
            )
        llamadas.append(args)
        return pendientes.pop(0)

    monkeypatch.setattr(builtins, "input", input_falso)
    return llamadas


# Newton 2x2 del cuaderno (docs/estado.md): de (1,5 ; 3,5) a (2,036 ; 2,844).
# |2,036 - 1,5| = 0,536 ; |2,844 - 3,5| = 0,656 -> maximo 0,656.
def test_error_maximo_newton2x2_cuaderno_primera_iteracion():
    assert error_maximo([2.036, 2.844], [1.5, 3.5]) == pytest.approx(0.656, abs=1e-12)


def test_error_maximo_acepta_arreglos_numpy():
    x_nuevo = np.array([2.036, 2.844])
    x_viejo = np.array([1.5, 3.5])
    assert error_maximo(x_nuevo, x_viejo) == pytest.approx(0.656, abs=1e-12)


def test_error_maximo_vectores_iguales():
    assert error_maximo([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0, abs=1e-12)


# Matrices sinteticas, verificadas a mano fila por fila.
def test_dominante_cumple_estricta():
    # 4 > 2 ; 5 > 3 ; 6 > 3
    assert es_diagonal_dominante([[4, 1, 1], [1, 5, 2], [1, 2, 6]]) is True


def test_dominante_no_cumple():
    # fila 1: 1 < 2
    assert es_diagonal_dominante([[1, 2], [3, 4]]) is False


def test_dominante_igualdad_no_cuenta():
    # fila 1: 2 = 2 (no estricta); filas 2 y 3 cumplen
    assert es_diagonal_dominante([[2, 1, 1], [1, 5, 2], [1, 2, 6]]) is False


def test_dominante_usa_valor_absoluto():
    # |-4| > 2 ; |-5| > 3 ; 6 > 3. Sin abs() en la diagonal daria False.
    assert es_diagonal_dominante([[-4, 1, 1], [1, -5, 2], [1, 2, 6]]) is True


def test_dominante_usa_valor_absoluto_fuera_de_la_diagonal():
    # fila 1: 4 < |-3| + |-3| = 6. Sin abs() en la suma daria 4 > -6 -> True.
    assert es_diagonal_dominante([[4, -3, -3], [1, 5, 2], [1, 2, 6]]) is False


# Lectura. Valores del caso Newton 2x2 (docs/estado.md) con coma decimal:
# J = [[6,5 ; 1,5], [36,75 ; 32,5]] y F(x0) = (-2,5 ; 1,625).
def test_convertir_fila_coma_decimal_jacobiano_newton():
    assert convertir_fila("6,5 1,5", 2) == pytest.approx([6.5, 1.5], abs=1e-12)


def test_convertir_fila_punto_decimal():
    assert convertir_fila("6.5 1.5", 2) == pytest.approx([6.5, 1.5], abs=1e-12)


def test_convertir_fila_negativo_f_newton():
    assert convertir_fila("-2,5 1,625", 2) == pytest.approx([-2.5, 1.625], abs=1e-12)


def test_convertir_fila_espacios_de_mas():
    assert convertir_fila("  36,75    32,5  ", 2) == pytest.approx([36.75, 32.5], abs=1e-12)


def test_convertir_fila_devuelve_float_nativo():
    fila = convertir_fila("4 1", 2)
    assert fila == pytest.approx([4.0, 1.0], abs=1e-12)
    assert all(type(v) is float for v in fila)


def test_convertir_fila_faltan_valores():
    with pytest.raises(ValueError):
        convertir_fila("6,5", 2)


def test_convertir_fila_sobran_valores():
    with pytest.raises(ValueError):
        convertir_fila("6,5 1,5 2", 2)


def test_convertir_fila_vacia():
    with pytest.raises(ValueError):
        convertir_fila("", 2)


def test_convertir_fila_solo_espacios():
    with pytest.raises(ValueError):
        convertir_fila("   ", 2)


def test_convertir_fila_valor_no_numerico():
    with pytest.raises(ValueError):
        convertir_fila("6,5 abc", 2)


def test_convertir_fila_rechaza_nan_e_inf():
    # float() acepta estos textos; el contrato los rechaza.
    for texto in ["nan 1", "inf 1", "-inf 1", "Infinity 1"]:
        with pytest.raises(ValueError):
            convertir_fila(texto, 2)


def test_convertir_fila_no_usa_input_ni_print(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, [])
    assert convertir_fila("6,5 1,5", 2) == pytest.approx([6.5, 1.5], abs=1e-12)
    assert llamadas == []
    assert capsys.readouterr().out == ""


def test_leer_vector_f_newton_primera_linea_valida(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["-2,5 1,625"])
    assert leer_vector(2) == pytest.approx([-2.5, 1.625], abs=1e-12)
    assert len(llamadas) == 1


def test_leer_vector_reintenta_tras_lineas_invalidas(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, ["", "-2,5", "-2,5 x", "-2,5 1,625"])
    assert leer_vector(2) == pytest.approx([-2.5, 1.625], abs=1e-12)
    assert len(llamadas) == 4
    assert capsys.readouterr().out != ""


def test_leer_matriz_jacobiano_newton(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["6,5 1,5", "36,75 32,5"])
    matriz = leer_matriz(2)
    assert len(matriz) == 2
    assert matriz[0] == pytest.approx([6.5, 1.5], abs=1e-12)
    assert matriz[1] == pytest.approx([36.75, 32.5], abs=1e-12)
    assert len(llamadas) == 2


def test_leer_matriz_devuelve_listas_sin_numpy(monkeypatch):
    _simular_input(monkeypatch, ["6,5 1,5", "36,75 32,5"])
    matriz = leer_matriz(2)
    assert type(matriz) is list
    assert len(matriz) == 2
    assert all(type(fila) is list for fila in matriz)


def test_leer_matriz_reintenta_solo_la_fila_invalida(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, ["6,5 1,5", "36,75", "36,75 32,5"])
    matriz = leer_matriz(2)
    assert matriz[0] == pytest.approx([6.5, 1.5], abs=1e-12)
    assert matriz[1] == pytest.approx([36.75, 32.5], abs=1e-12)
    assert len(llamadas) == 3
    assert capsys.readouterr().out != ""


# Sistema 3x3 de Chapra y Canale (docs/casos-de-prueba.md) con coma decimal.
def test_leer_matriz_3x3_chapra(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["3 -0,1 -0,2", "0,1 7 -0,3", "0,3 -0,2 10"])
    matriz = leer_matriz(3)
    assert len(matriz) == 3
    assert matriz[0] == pytest.approx([3.0, -0.1, -0.2], abs=1e-12)
    assert matriz[1] == pytest.approx([0.1, 7.0, -0.3], abs=1e-12)
    assert matriz[2] == pytest.approx([0.3, -0.2, 10.0], abs=1e-12)
    assert len(llamadas) == 3


def test_leer_vector_3_chapra(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["7,85 -19,3 71,4"])
    assert leer_vector(3) == pytest.approx([7.85, -19.3, 71.4], abs=1e-12)
    assert len(llamadas) == 1


# Tabla de iteraciones. Gauss-Seidel 3x3 de Chapra (docs/casos-de-prueba.md);
# errores recalculados a mano: 7.005610 y 0.373890.
HISTORIAL_CHAPRA = [
    (0, [0, 0, 0], None),
    (1, [2.616667, -2.794524, 7.005610], 7.005610),
    (2, [2.990557, -2.499625, 7.000291], 0.373890),
]

TABLA_CHAPRA = [
    ["k", "x1", "x2", "x3", "error"],
    ["0", "0.000000", "0.000000", "0.000000", "-"],
    ["1", "2.616667", "-2.794524", "7.005610", "7.005610"],
    ["2", "2.990557", "-2.499625", "7.000291", "0.373890"],
]


def _lineas_impresas(capsys):
    return capsys.readouterr().out.splitlines()


def test_imprimir_tabla_gauss_seidel_chapra(capsys):
    imprimir_tabla(HISTORIAL_CHAPRA)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == TABLA_CHAPRA


def test_imprimir_tabla_numero_de_lineas(capsys):
    imprimir_tabla(HISTORIAL_CHAPRA)
    assert len(_lineas_impresas(capsys)) == 1 + len(HISTORIAL_CHAPRA)


def test_imprimir_tabla_lineas_misma_longitud(capsys):
    imprimir_tabla(HISTORIAL_CHAPRA)
    assert len({len(linea) for linea in _lineas_impresas(capsys)}) == 1


# Newton 2x2 (docs/estado.md): k = 1 en (2.03603 ; 2.84388), error 0.65612.
def test_imprimir_tabla_newton_5_decimales(capsys):
    historial = [
        (0, [1.5, 3.5], None),
        (1, [2.03603, 2.84388], 0.65612),
    ]
    imprimir_tabla(historial, decimales=5)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [
        ["k", "x1", "x2", "error"],
        ["0", "1.50000", "3.50000", "-"],
        ["1", "2.03603", "2.84388", "0.65612"],
    ]


def test_imprimir_tabla_acepta_arreglos_numpy(capsys):
    historial = [(k, np.array(x, dtype=float), error) for k, x, error in HISTORIAL_CHAPRA]
    imprimir_tabla(historial)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == TABLA_CHAPRA


def test_imprimir_tabla_devuelve_none_sin_input(monkeypatch):
    llamadas = _simular_input(monkeypatch, [])
    assert imprimir_tabla(HISTORIAL_CHAPRA) is None
    assert llamadas == []


def test_imprimir_tabla_alineada_con_k_de_dos_digitos(capsys):
    # Valores arbitrarios: solo importa la alineacion.
    historial = [(0, [0.0, 0.0], None)]
    historial += [(k, [k * 0.5, -k * 1.25], 1.0 / k) for k in range(1, 11)]
    imprimir_tabla(historial)
    lineas = _lineas_impresas(capsys)
    assert len(lineas) == 12
    assert len({len(linea) for linea in lineas}) == 1
    assert lineas[-1].split()[0] == "10"
