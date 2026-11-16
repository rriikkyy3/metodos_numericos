import numpy as np
import pytest

from newton2x2 import f_cuaderno, inversa_2x2, jacobiano_cuaderno, newton_2x2


# Newton 2x2 del cuaderno (docs/estado.md): x^2 + xy - 10 = 0 ; y + 3xy^2 - 57 = 0.
X0_CUADERNO = [1.5, 3.5]
J_X0_CUADERNO = [[6.5, 1.5], [36.75, 32.5]]
# det = 156.125; inversa recalculada a mano.
INVERSA_J_X0 = [[0.20816653, -0.00960769], [-0.23538831, 0.04163331]]

# k = 1 de docs/estado.md; k = 2 recalculada a mano; k = 3 de un script de Ricardo.
ITERACIONES_CUADERNO = [
    (1, [2.03602882, 2.84387510], 0.65612490),
    (2, [1.99870061, 3.00228856], 0.15841346),
    (3, [1.99999998, 2.99999941], 0.00228915),
]


# Sistema general: circunferencia y recta, soluciones (1, 2) y (-2, -1).
# Desde (1, 1): x1 = (1.25, 2.25) con error 1.25 y x2 = (57/56, 113/56) con
# error 13/56, exactos a mano; luego e(k+1) = e(k)^2 / 3 y para en k = 5.
def f_circulo_recta(x, y):
    return [x**2 + y**2 - 5, x - y + 1]


def j_circulo_recta(x, y):
    return [[2 * x, 2 * y], [1.0, -1.0]]


def _assert_filas(matriz, esperada, tol):
    """pytest.approx no admite listas anidadas: compara fila por fila."""
    assert len(matriz) == len(esperada)
    for fila, fila_esperada in zip(matriz, esperada):
        assert fila == pytest.approx(fila_esperada, abs=tol)


def _assert_iteraciones(historial, esperadas, tol):
    for k, x, error in esperadas:
        assert historial[k][0] == k
        assert historial[k][1] == pytest.approx(x, abs=tol)
        assert historial[k][2] == pytest.approx(error, abs=tol)


# F y J del cuaderno: valores exactos en binario.
def test_f_cuaderno_en_x0():
    assert f_cuaderno(1.5, 3.5) == [-2.5, 1.625]


def test_jacobiano_cuaderno_en_x0():
    assert jacobiano_cuaderno(1.5, 3.5) == J_X0_CUADERNO


def test_f_cuaderno_se_anula_en_la_solucion():
    assert f_cuaderno(2.0, 3.0) == [0.0, 0.0]


# inversa_2x2.
def test_inversa_jacobiano_cuaderno_en_x0():
    _assert_filas(inversa_2x2(J_X0_CUADERNO), INVERSA_J_X0, 1e-8)


def test_inversa_2x2_exacta():
    # det = 10.
    _assert_filas(inversa_2x2([[4, 7], [2, 6]]), [[0.6, -0.7], [-0.2, 0.4]], 1e-12)


def test_inversa_por_M_da_identidad():
    for M in [J_X0_CUADERNO, [[4, 7], [2, 6]]]:
        producto = np.array(M) @ np.array(inversa_2x2(M))
        np.testing.assert_allclose(producto, np.eye(2), rtol=0, atol=1e-12)


def test_inversa_2x2_singular():
    with pytest.raises(ValueError):
        inversa_2x2([[1, 2], [2, 4]])


def test_inversa_2x2_devuelve_listas_de_float_nativo():
    inversa = inversa_2x2(np.array([[4.0, 7.0], [2.0, 6.0]]))
    assert type(inversa) is list
    assert len(inversa) == 2
    for fila in inversa:
        assert type(fila) is list
        assert len(fila) == 2
        assert all(type(v) is float for v in fila)


def test_inversa_2x2_no_modifica_M():
    M_lista = [[4.0, 7.0], [2.0, 6.0]]
    inversa_2x2(M_lista)
    assert M_lista == [[4.0, 7.0], [2.0, 6.0]]

    M_arreglo = np.array([[4.0, 7.0], [2.0, 6.0]])
    inversa_2x2(M_arreglo)
    assert np.array_equal(M_arreglo, np.array([[4.0, 7.0], [2.0, 6.0]]))


# newton_2x2 con el sistema del cuaderno.
def test_newton_cuaderno_iteraciones_1_a_3():
    historial = newton_2x2(f_cuaderno, jacobiano_cuaderno, X0_CUADERNO, 1e-12, max_iteraciones=3)
    _assert_iteraciones(historial, ITERACIONES_CUADERNO, 1e-8)


# Errores: k = 3 da 0.00228915 y k = 4 da 5.87e-7 (script de Ricardo).
def test_newton_cuaderno_converge():
    historial = newton_2x2(f_cuaderno, jacobiano_cuaderno, X0_CUADERNO, 1e-6)
    k, x, error = historial[-1]
    assert k == 4
    assert len(historial) == 5
    assert error == pytest.approx(5.87e-7, abs=1e-8)
    assert error < 1e-6
    assert x == pytest.approx([2.0, 3.0], abs=1e-6)


def test_newton_primera_fila_y_k_consecutivo():
    historial = newton_2x2(f_cuaderno, jacobiano_cuaderno, X0_CUADERNO, 1e-12, max_iteraciones=3)
    k, x, error = historial[0]
    assert k == 0
    assert x == pytest.approx([1.5, 3.5], abs=1e-12)
    assert error is None
    assert [fila[0] for fila in historial] == list(range(len(historial)))


def test_newton_parada_estricta_error_igual_a_tolerancia():
    # El error de k = 1 es 1.25 exacto: con < se detiene en k = 2; con <= en k = 1.
    historial = newton_2x2(f_circulo_recta, j_circulo_recta, [1.0, 1.0], 1.25)
    assert len(historial) == 3
    assert historial[1][2] == pytest.approx(1.25, abs=1e-12)


def test_newton_max_iteraciones_sin_converger():
    historial = newton_2x2(f_cuaderno, jacobiano_cuaderno, X0_CUADERNO, 1e-12, max_iteraciones=2)
    assert len(historial) == 3


def test_newton_filas_independientes():
    x0 = [1.5, 3.5]
    historial = newton_2x2(f_cuaderno, jacobiano_cuaderno, x0, 1e-12, max_iteraciones=3)
    assert historial[0][1] == pytest.approx([1.5, 3.5], abs=1e-12)
    _assert_iteraciones(historial, ITERACIONES_CUADERNO[:2], 1e-8)
    assert historial[0][1] is not x0
    for i in range(len(historial)):
        for j in range(i + 1, len(historial)):
            assert historial[i][1] is not historial[j][1]


def test_newton_no_modifica_x0():
    x0 = list(X0_CUADERNO)
    newton_2x2(f_cuaderno, jacobiano_cuaderno, x0, 1e-6)
    assert x0 == X0_CUADERNO

    x0 = np.array(X0_CUADERNO)
    newton_2x2(f_cuaderno, jacobiano_cuaderno, x0, 1e-6)
    assert np.array_equal(x0, np.array(X0_CUADERNO))


def test_newton_acepta_arreglo_numpy():
    historial = newton_2x2(
        f_cuaderno, jacobiano_cuaderno, np.array(X0_CUADERNO), 1e-12, max_iteraciones=2
    )
    _assert_iteraciones(historial, ITERACIONES_CUADERNO[:2], 1e-8)


def test_newton_tipos_de_retorno():
    # Con x0 de NumPy, F y J reciben np.float64: type(v) is float lo rechaza si se cuela.
    historial = newton_2x2(
        f_cuaderno, jacobiano_cuaderno, np.array(X0_CUADERNO), 1e-12, max_iteraciones=2
    )
    assert type(historial) is list
    for fila in historial:
        assert type(fila) is tuple
        assert len(fila) == 3
        k, x, error = fila
        assert type(k) is int
        assert type(x) is list
        assert len(x) == 2
        assert all(type(v) is float for v in x)
        if k == 0:
            assert error is None
        else:
            assert type(error) is float


def test_newton_jacobiano_singular():
    # J(0, 0) = [[0, 0], [0, 1]], det = 0.
    with pytest.raises(ValueError):
        newton_2x2(f_cuaderno, jacobiano_cuaderno, [0.0, 0.0], 1e-6)


def test_newton_sistema_general_circulo_recta():
    historial = newton_2x2(f_circulo_recta, j_circulo_recta, [1.0, 1.0], 1e-6)
    _assert_iteraciones(historial, [
        (1, [1.25, 2.25], 1.25),
        (2, [57 / 56, 113 / 56], 13 / 56),
    ], 1e-12)
    k, x, error = historial[-1]
    assert k == 5
    assert x == pytest.approx([1.0, 2.0], abs=1e-6)
    assert error < 1e-6
