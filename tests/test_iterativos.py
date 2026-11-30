import copy
import math

import numpy as np
import pytest

from iterativos import gauss_seidel, jacobi


METODOS = [jacobi, gauss_seidel]

# Sistema 3x3 de Chapra y Canale (docs/casos-de-prueba.md), desde (0, 0, 0).
A_CHAPRA = [[3.0, -0.1, -0.2], [0.1, 7.0, -0.3], [0.3, -0.2, 10.0]]
B_CHAPRA = [7.85, -19.3, 71.4]
X0_CHAPRA = [0.0, 0.0, 0.0]
X_CHAPRA = [3.0, -2.5, 7.0]

# Iteraciones del documento, a 6 decimales. Jacobi k = 2 calculado y
# recalculado a mano, sin fuente externa.
GAUSS_SEIDEL_CHAPRA = [
    (1, [2.616667, -2.794524, 7.005610], 7.005610),
    (2, [2.990557, -2.499625, 7.000291], 0.373890),
]
JACOBI_CHAPRA = [
    (1, [2.616667, -2.757143, 7.140000], 7.140000),
    (2, [3.000762, -2.488524, 7.006357], 0.384095),
]


def _assert_iteraciones(historial, esperadas):
    for k, x, error in esperadas:
        assert historial[k][0] == k
        assert historial[k][1] == pytest.approx(x, abs=1e-6)
        assert historial[k][2] == pytest.approx(error, abs=1e-6)


def test_gauss_seidel_chapra_iteraciones_1_y_2():
    historial = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-12, max_iteraciones=2)
    _assert_iteraciones(historial, GAUSS_SEIDEL_CHAPRA)


def test_jacobi_chapra_iteraciones_1_y_2():
    historial = jacobi(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-12, max_iteraciones=2)
    _assert_iteraciones(historial, JACOBI_CHAPRA)


def test_primera_fila_y_k_consecutivo():
    for metodo in METODOS:
        historial = metodo(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-12, max_iteraciones=3)
        k, x, error = historial[0]
        assert k == 0
        assert x == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
        assert error is None
        assert [fila[0] for fila in historial] == list(range(len(historial)))


# Errores calculados: Jacobi k = 6 da 1.27e-6 y k = 7 da 8.7e-8;
# Gauss-Seidel k = 4 da 3.2e-5 y k = 5 da 3.5e-7.
def test_jacobi_converge_chapra():
    historial = jacobi(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-6)
    k, x, error = historial[-1]
    assert k == 7
    assert len(historial) == 8
    assert x == pytest.approx(X_CHAPRA, abs=1e-6)
    assert error < 1e-6


def test_gauss_seidel_converge_chapra():
    historial = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-6)
    k, x, error = historial[-1]
    assert k == 5
    assert len(historial) == 6
    assert x == pytest.approx(X_CHAPRA, abs=1e-6)
    assert error < 1e-6


def test_se_detiene_en_la_primera_que_cumple():
    # Errores de k = 1: 7.14 (Jacobi) y 7.005610 (Gauss-Seidel), ambos < 10.
    for metodo in METODOS:
        historial = metodo(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 10)
        assert len(historial) == 2
        assert historial[-1][0] == 1


def test_parada_estricta_error_igual_a_tolerancia():
    # x1 = (1, 1) con error 1.0 exacto; x2 = (1, 1) con error 0.0.
    # Con < se detiene en k = 2; con <= se detendria en k = 1.
    for metodo in METODOS:
        historial = metodo([[2.0, 0.0], [0.0, 2.0]], [2.0, 2.0], [0.0, 0.0], 1.0)
        assert len(historial) == 3
        assert historial[0][2] is None
        assert historial[1][2] == pytest.approx(1.0, abs=1e-12)
        assert historial[2][2] == pytest.approx(0.0, abs=1e-12)


def test_max_iteraciones_sin_converger():
    for metodo in METODOS:
        historial = metodo(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-12, max_iteraciones=2)
        assert len(historial) == 3


def test_filas_independientes():
    for metodo, esperadas in [(jacobi, JACOBI_CHAPRA), (gauss_seidel, GAUSS_SEIDEL_CHAPRA)]:
        x0 = [0.0, 0.0, 0.0]
        historial = metodo(A_CHAPRA, B_CHAPRA, x0, 1e-12, max_iteraciones=3)
        assert historial[0][1] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
        _assert_iteraciones(historial, esperadas)
        assert historial[0][1] is not x0
        for i in range(len(historial)):
            for j in range(i + 1, len(historial)):
                assert historial[i][1] is not historial[j][1]


def test_no_modifica_entradas():
    for metodo in METODOS:
        A, b, x0 = copy.deepcopy(A_CHAPRA), list(B_CHAPRA), list(X0_CHAPRA)
        metodo(A, b, x0, 1e-6)
        assert A == A_CHAPRA
        assert b == B_CHAPRA
        assert x0 == X0_CHAPRA

        A, b, x0 = np.array(A_CHAPRA), np.array(B_CHAPRA), np.array(X0_CHAPRA)
        metodo(A, b, x0, 1e-6)
        assert np.array_equal(A, np.array(A_CHAPRA))
        assert np.array_equal(b, np.array(B_CHAPRA))
        assert np.array_equal(x0, np.array(X0_CHAPRA))


def test_acepta_arreglos_numpy():
    for metodo, esperadas in [(jacobi, JACOBI_CHAPRA), (gauss_seidel, GAUSS_SEIDEL_CHAPRA)]:
        historial = metodo(
            np.array(A_CHAPRA), np.array(B_CHAPRA), np.array(X0_CHAPRA), 1e-12, max_iteraciones=2
        )
        _assert_iteraciones(historial, esperadas)


def test_tipos_de_retorno():
    # Entradas de NumPy: type(v) is float rechaza un np.float64 que se cuele.
    for metodo in METODOS:
        historial = metodo(
            np.array(A_CHAPRA), np.array(B_CHAPRA), np.array(X0_CHAPRA), 1e-12, max_iteraciones=2
        )
        assert type(historial) is list
        for fila in historial:
            assert type(fila) is tuple
            assert len(fila) == 3
            k, x, error = fila
            assert type(k) is int
            assert type(x) is list
            assert all(type(v) is float for v in x)
            if k == 0:
                assert error is None
            else:
                assert type(error) is float


def test_cero_en_la_diagonal():
    for metodo in METODOS:
        with pytest.raises(ValueError):
            metodo([[0.0, 1.0], [1.0, 1.0]], [1.0, 1.0], [0.0, 0.0], 1e-6)


def test_cero_en_la_diagonal_sugiere_reordenar():
    # JACOBI.pdf, diapositiva 13: el ejercicio tal como está escrito tiene un
    # cero en la diagonal. El mensaje debe sugerir reordenar las ecuaciones.
    A = [[6, -2, 1], [1, 0, 4], [-2, 5, 0]]
    b = [4.6, 14.5, 8.7]
    for metodo in METODOS:
        with pytest.raises(ValueError, match="(?i)reorden"):
            metodo(A, b, [0, 0, 0], 1e-6)


def test_matriz_no_dominante_se_procesa():
    # Chapra con las filas 1 y 2 intercambiadas: no es diagonal dominante.
    A = [[0.1, 7.0, -0.3], [3.0, -0.1, -0.2], [0.3, -0.2, 10.0]]
    b = [-19.3, 7.85, 71.4]
    for metodo in METODOS:
        historial = metodo(A, b, X0_CHAPRA, 1e-6, max_iteraciones=3)
        assert len(historial) == 4


# SOR: gauss_seidel con w. Valores calculados con un script de Ricardo y
# recalculados a mano (w = 1.2 hasta k = 2, w = 0.5 en k = 1).
def test_sor_w_1_2_chapra_iteraciones_1_y_2():
    historial = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-12, max_iteraciones=2, w=1.2)
    _assert_iteraciones(historial, [
        (1, [3.140000, -3.362400, 8.374262], 8.374262),
        (2, [3.047445, -2.257657, 6.729256], 1.645007),
    ])


def test_sor_w_0_5_chapra_iteracion_1():
    historial = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-12, max_iteraciones=1, w=0.5)
    assert len(historial) == 2
    _assert_iteraciones(historial, [(1, [1.308333, -1.387917, 3.536496], 3.536496)])


def test_sor_w_1_igual_a_gauss_seidel():
    # Con (1 - w) * x_anterior + w * x_gs y w = 1 el resultado es exacto.
    sin_w = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-6)
    con_w = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-6, w=1)
    assert con_w == sin_w


# Errores del script: k = 10: 1.068e-5 ; k = 11: 2.310e-6 ; k = 12: 4.952e-7
# (cociente ~0.21). A mano hasta k = 5 el cociente era 0.24 y apuntaba a k = 12.
def test_sor_w_1_2_converge_chapra():
    historial = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-6, w=1.2)
    k, x, error = historial[-1]
    assert k == 12
    assert len(historial) == 13
    assert x == pytest.approx(X_CHAPRA, abs=1e-6)
    assert error < 1e-6


def test_sor_w_invalido():
    for w in [0, 2, -0.5, 2.5]:
        with pytest.raises(ValueError):
            gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-6, w=w)


def test_sor_w_cerca_de_los_limites_es_valido():
    for w in [0.01, 1.99]:
        historial = gauss_seidel(A_CHAPRA, B_CHAPRA, X0_CHAPRA, 1e-6, max_iteraciones=1, w=w)
        assert len(historial) == 2


# Casos de clase: diapositivas del profesor, GAUS-SEIDEL_SOR.pdf y JACOBI.pdf.
def test_sor_w_1_25_diapositiva():
    # GAUS-SEIDEL_SOR.pdf, diapositiva 7 (w = 1.25).
    # k = 1 recalculada a mano: 6.3125 ; 3.51953125 ; -6.650146484375.
    A = [[4, 3, 0], [3, 4, -1], [0, -1, 4]]
    b = [24, 30, -24]
    x0 = [1, 1, 1]
    historial = gauss_seidel(A, b, x0, 1e-7, w=1.25)
    assert historial[1][1] == pytest.approx([6.3125000, 3.5195312, -6.6501465], abs=1e-7)
    assert historial[2][1] == pytest.approx([2.6223145, 3.9585266, -4.6004238], abs=1e-7)
    assert historial[3][1] == pytest.approx([3.1333027, 4.0102646, -5.0966863], abs=1e-7)
    k, x, error = historial[-1]
    assert k == 15
    assert x == pytest.approx([3, 4, -5], abs=1e-6)
    assert error < 1e-7

    # Con w = 1 (Gauss-Seidel) tarda 32: SOR tarda menos.
    k_gauss_seidel = gauss_seidel(A, b, x0, 1e-7, w=1)[-1][0]
    assert k_gauss_seidel == 32
    assert k < k_gauss_seidel


def test_sor_w_1_2_diapositiva_tolerancia_0_02():
    # GAUS-SEIDEL_SOR.pdf, diapositiva 7 (w = 1.2 y tolerancia 0.02).
    # k = 1 recalculada a mano: 3.4 ; -2.44 ; 2.6992.
    A = [[4, 1, -1], [-1, 3, 1], [2, 2, 5]]
    b = [12, -8, 14]
    historial = gauss_seidel(A, b, [1, 1, 1], 0.02, w=1.2)
    assert historial[1][1] == pytest.approx([3.4, -2.44, 2.6992], abs=1e-9)
    assert historial[6][2] == pytest.approx(0.0248, abs=5e-5)
    assert historial[7][2] == pytest.approx(0.0071, abs=5e-5)
    k, x, _ = historial[-1]
    assert k == 7
    assert len(historial) == 8
    assert x == pytest.approx([4, -2, 2], abs=0.01)


def test_jacobi_ejercicio_requiere_reordenar():
    # JACOBI.pdf, diapositiva 13 (ejercicio).
    # Tal como está en la diapositiva hay un cero en la diagonal.
    with pytest.raises(ValueError):
        jacobi([[6, -2, 1], [1, 0, 4], [-2, 5, 0]], [4.6, 14.5, 8.7], [0, 0, 0], 1e-6)

    # Con las filas 2 y 3 intercambiadas.
    historial = jacobi([[6, -2, 1], [-2, 5, 0], [1, 0, 4]], [4.6, 8.7, 14.5], [0, 0, 0], 1e-6)
    _, x, error = historial[-1]
    assert error < 1e-6
    assert x == pytest.approx([0.9, 2.1, 3.4], abs=1e-5)


# Corte por valores no finitos: si algun componente del vector nuevo es inf o
# nan, el error de esa fila es inf y la iteracion se detiene ahi. Recalculado
# a mano y confirmado por Ricardo con su implementacion.
A_ENORME = [[1, 1e308], [1e308, 1]]


def test_jacobi_se_detiene_con_error_no_finito():
    # b = x0 = (1, 1): k = 1 da (-1e308, -1e308) con error 1e308, todavia
    # finito; en k = 2, 1e308 por 1e308 desborda y da (inf, inf).
    historial = jacobi(A_ENORME, [1, 1], [1, 1], 1e-6)
    assert len(historial) == 3
    assert historial[1][1] == pytest.approx([-1e308, -1e308], rel=1e-12)
    assert historial[1][2] == pytest.approx(1e308, rel=1e-12)
    k, x, error = historial[-1]
    assert k == 2
    assert x == [math.inf, math.inf]
    assert error == math.inf


def test_gauss_seidel_se_detiene_con_error_no_finito():
    # Con el x1 nuevo, x2 ya desborda en k = 1.
    for w in [1, 0.5]:
        historial = gauss_seidel(A_ENORME, [1, 1], [1, 1], 1e-6, w=w)
        assert len(historial) == 2, w
        k, x, error = historial[-1]
        assert k == 1, w
        assert x[1] == math.inf, w
        assert error == math.inf, w


def test_iterativos_nan_en_x_no_es_convergencia():
    # En la fila 1, (1e308)(10) + (1e308)(-10) es inf - inf = nan. Las otras
    # dos ecuaciones ya se cumplen: sin el corte, el error sale 0 y se da por
    # convergido con un nan en x.
    A = [[1, 1e308, 1e308], [0, 1, 0], [0, 0, 1]]
    b = [0, 10, -10]
    for metodo in METODOS:
        historial = metodo(A, b, [0, 10, -10], 1e-6)
        assert len(historial) == 2, metodo.__name__
        k, x, error = historial[-1]
        assert k == 1, metodo.__name__
        assert math.isnan(x[0]), metodo.__name__
        assert error == math.inf, metodo.__name__
