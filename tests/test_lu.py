import copy

import numpy as np
import pytest

from lu import factorizar_lu, resolver_lu, sustitucion_adelante, sustitucion_atras


# Sistema 3x3 de Chapra y Canale (docs/casos-de-prueba.md).
A_CHAPRA = [[3.0, -0.1, -0.2], [0.1, 7.0, -0.3], [0.3, -0.2, 10.0]]
B_CHAPRA = [7.85, -19.3, 71.4]
X_CHAPRA = [3.0, -2.5, 7.0]

# Valores esperados, redondeados a 8 decimales.
L_DOOLITTLE = [[1.0, 0.0, 0.0], [0.03333333, 1.0, 0.0], [0.1, -0.02712994, 1.0]]
U_DOOLITTLE = [[3.0, -0.1, -0.2], [0.0, 7.00333333, -0.29333333], [0.0, 0.0, 10.01204188]]
D_DOOLITTLE = [7.85, -19.56166667, 70.08429319]

# Crout: calculado y recalculado a mano, sin fuente externa.
L_CROUT = [[3.0, 0.0, 0.0], [0.1, 7.00333333, 0.0], [0.3, -0.19, 10.01204188]]
U_CROUT = [[1.0, -0.03333333, -0.06666667], [0.0, 1.0, -0.04188482], [0.0, 0.0, 1.0]]
D_CROUT = [2.61666667, -2.79319372, 7.0]

# Entradas sin redondear para las sustituciones: con L redondeada a 1e-8,
# el error en d ya supera 1e-8.
_u22 = 7.0 - (0.1 / 3) * (-0.1)
_u23 = -0.3 - (0.1 / 3) * (-0.2)
_l32 = (-0.2 - 0.1 * (-0.1)) / _u22
_u33 = 10.0 - 0.1 * (-0.2) - _l32 * _u23
L_DOOLITTLE_EXACTA = [[1.0, 0.0, 0.0], [0.1 / 3, 1.0, 0.0], [0.1, _l32, 1.0]]
U_DOOLITTLE_EXACTA = [[3.0, -0.1, -0.2], [0.0, _u22, _u23], [0.0, 0.0, _u33]]
_d2 = -19.3 - (0.1 / 3) * 7.85
D_DOOLITTLE_EXACTO = [7.85, _d2, 71.4 - 0.1 * 7.85 - _l32 * _d2]

_u12c = -0.1 / 3
_u13c = -0.2 / 3
_l22c = 7.0 - 0.1 * _u12c
_l32c = -0.2 - 0.3 * _u12c
_u23c = (-0.3 - 0.1 * _u13c) / _l22c
_l33c = 10.0 - 0.3 * _u13c - _l32c * _u23c
L_CROUT_EXACTA = [[3.0, 0.0, 0.0], [0.1, _l22c, 0.0], [0.3, _l32c, _l33c]]
U_CROUT_EXACTA = [[1.0, _u12c, _u13c], [0.0, 1.0, _u23c], [0.0, 0.0, 1.0]]
_d1c = 7.85 / 3
_d2c = (-19.3 - 0.1 * _d1c) / _l22c
D_CROUT_EXACTO = [_d1c, _d2c, (71.4 - 0.3 * _d1c - _l32c * _d2c) / _l33c]

# 2x2 con valores exactos en binario.
A_2X2 = [[4.0, 3.0], [6.0, 3.0]]


def _assert_filas(matriz, esperada, tol):
    """pytest.approx no admite listas anidadas: compara fila por fila."""
    assert len(matriz) == len(esperada)
    for fila, fila_esperada in zip(matriz, esperada):
        assert fila == pytest.approx(fila_esperada, abs=tol)


# Doolittle, Chapra 3x3.
def test_doolittle_chapra_L():
    L, _ = factorizar_lu(A_CHAPRA)
    _assert_filas(L, L_DOOLITTLE, 1e-8)


def test_doolittle_chapra_U():
    _, U = factorizar_lu(A_CHAPRA)
    _assert_filas(U, U_DOOLITTLE, 1e-8)


def test_doolittle_estructura():
    L, U = factorizar_lu(A_CHAPRA, "doolittle")
    n = len(A_CHAPRA)
    for i in range(n):
        assert L[i][i] == 1.0
        for j in range(n):
            if j > i:
                assert L[i][j] == 0.0
            if j < i:
                assert U[i][j] == 0.0


def test_doolittle_LU_reproduce_A_chapra():
    L, U = factorizar_lu(A_CHAPRA, "doolittle")
    np.testing.assert_allclose(np.array(L) @ np.array(U), np.array(A_CHAPRA), rtol=0, atol=1e-12)


def test_sustitucion_adelante_doolittle_chapra():
    d = sustitucion_adelante(L_DOOLITTLE_EXACTA, B_CHAPRA)
    assert d == pytest.approx(D_DOOLITTLE, abs=1e-8)


def test_sustitucion_atras_doolittle_chapra():
    x = sustitucion_atras(U_DOOLITTLE_EXACTA, D_DOOLITTLE_EXACTO)
    assert x == pytest.approx(X_CHAPRA, abs=1e-10)


def test_resolver_lu_doolittle_chapra():
    assert resolver_lu(A_CHAPRA, B_CHAPRA) == pytest.approx(X_CHAPRA, abs=1e-10)


# Crout, Chapra 3x3.
def test_crout_chapra_L():
    L, _ = factorizar_lu(A_CHAPRA, "crout")
    _assert_filas(L, L_CROUT, 1e-8)


def test_crout_chapra_U():
    _, U = factorizar_lu(A_CHAPRA, "crout")
    _assert_filas(U, U_CROUT, 1e-8)


def test_crout_estructura():
    L, U = factorizar_lu(A_CHAPRA, "crout")
    n = len(A_CHAPRA)
    for i in range(n):
        assert U[i][i] == 1.0
        for j in range(n):
            if j > i:
                assert L[i][j] == 0.0
            if j < i:
                assert U[i][j] == 0.0


def test_crout_LU_reproduce_A_chapra():
    L, U = factorizar_lu(A_CHAPRA, "crout")
    np.testing.assert_allclose(np.array(L) @ np.array(U), np.array(A_CHAPRA), rtol=0, atol=1e-12)


def test_sustitucion_adelante_crout_chapra():
    d = sustitucion_adelante(L_CROUT_EXACTA, B_CHAPRA)
    assert d == pytest.approx(D_CROUT, abs=1e-8)


def test_sustitucion_atras_crout_chapra():
    x = sustitucion_atras(U_CROUT_EXACTA, D_CROUT_EXACTO)
    assert x == pytest.approx(X_CHAPRA, abs=1e-10)


def test_resolver_lu_crout_chapra():
    assert resolver_lu(A_CHAPRA, B_CHAPRA, "crout") == pytest.approx(X_CHAPRA, abs=1e-10)


# 2x2 exacto.
def test_doolittle_2x2_exacto():
    L, U = factorizar_lu(A_2X2, "doolittle")
    _assert_filas(L, [[1.0, 0.0], [1.5, 1.0]], 1e-12)
    _assert_filas(U, [[4.0, 3.0], [0.0, -1.5]], 1e-12)


def test_crout_2x2_exacto():
    L, U = factorizar_lu(A_2X2, "crout")
    _assert_filas(L, [[4.0, 0.0], [6.0, -1.5]], 1e-12)
    _assert_filas(U, [[1.0, 0.75], [0.0, 1.0]], 1e-12)


# Errores y contrato.
def test_doolittle_pivote_cero():
    with pytest.raises(ValueError):
        factorizar_lu([[0.0, 1.0], [1.0, 1.0]], "doolittle")


def test_crout_pivote_cero():
    with pytest.raises(ValueError):
        factorizar_lu([[0.0, 1.0], [1.0, 1.0]], "crout")


def test_pivote_cero_en_medio():
    # u22 = 0 en Doolittle y l22 = 0 en Crout.
    for variante in ["doolittle", "crout"]:
        with pytest.raises(ValueError):
            factorizar_lu([[1.0, 1.0, 1.0], [1.0, 1.0, 2.0], [1.0, 2.0, 3.0]], variante)


def test_pivote_cero_al_final():
    # u22 = 0 en Doolittle y l22 = 0 en Crout; la factorizacion no divide por el.
    for variante in ["doolittle", "crout"]:
        with pytest.raises(ValueError):
            factorizar_lu([[1.0, 1.0], [1.0, 1.0]], variante)


def test_variante_desconocida():
    with pytest.raises(ValueError):
        factorizar_lu(A_CHAPRA, "gauss")


def test_factorizar_no_modifica_A():
    for variante in ["doolittle", "crout"]:
        A_lista = copy.deepcopy(A_CHAPRA)
        factorizar_lu(A_lista, variante)
        assert A_lista == A_CHAPRA

        A_arreglo = np.array(A_CHAPRA)
        factorizar_lu(A_arreglo, variante)
        assert np.array_equal(A_arreglo, np.array(A_CHAPRA))


def test_factorizar_acepta_arreglo_numpy():
    for variante in ["doolittle", "crout"]:
        L_lista, U_lista = factorizar_lu(A_CHAPRA, variante)
        L_arreglo, U_arreglo = factorizar_lu(np.array(A_CHAPRA), variante)
        _assert_filas(L_arreglo, L_lista, 1e-12)
        _assert_filas(U_arreglo, U_lista, 1e-12)


def test_factorizar_devuelve_listas_de_float_nativo():
    for variante in ["doolittle", "crout"]:
        for M in factorizar_lu(A_CHAPRA, variante):
            assert type(M) is list
            for fila in M:
                assert type(fila) is list
                assert all(type(v) is float for v in fila)


def test_sustituciones_devuelven_float_nativo():
    # A_2X2 con x = (1, 1): b = (7, 9), d = (7, -1.5).
    d = sustitucion_adelante([[1.0, 0.0], [1.5, 1.0]], [7.0, 9.0])
    x = sustitucion_atras([[4.0, 3.0], [0.0, -1.5]], d)
    for v in (d, x):
        assert type(v) is list
        assert all(type(e) is float for e in v)


# Casos de clase: diapositivas del profesor, FACTORIZACION_L_U_.pdf.
def _assert_A_por_x_da_b(A, x, b, tol):
    np.testing.assert_allclose(np.array(A) @ np.array(x), np.array(b), rtol=0, atol=tol)


def test_doolittle_diapositiva_7():
    # FACTORIZACION_L_U_.pdf, diapositiva 7.
    L, U = factorizar_lu([[-2, 4, -1], [4, -5, 4], [-6, -3, -14]], "doolittle")
    _assert_filas(L, [[1, 0, 0], [-2, 1, 0], [3, -5, 1]], 1e-12)
    _assert_filas(U, [[-2, 4, -1], [0, 3, 2], [0, 0, -1]], 1e-12)


def test_resolver_lu_diapositivas_8_a_10():
    # FACTORIZACION_L_U_.pdf, diapositivas 8 a 10.
    A = [[2, -3, 1], [-4, 9, 2], [6, -12, -2]]
    b = [3, 4, -2]
    L, U = factorizar_lu(A, "doolittle")
    _assert_filas(L, [[1, 0, 0], [-2, 1, 0], [3, -1, 1]], 1e-12)
    _assert_filas(U, [[2, -3, 1], [0, 3, 4], [0, 0, -1]], 1e-12)
    assert sustitucion_adelante(L, b) == pytest.approx([3, 10, -1], abs=1e-12)
    x = resolver_lu(A, b)
    assert x == pytest.approx([4, 2, 1], abs=1e-12)
    # La diapositiva comprueba A·x = b.
    _assert_A_por_x_da_b(A, x, b, 1e-12)


def test_resolver_lu_ejercicios_diapositiva_13():
    # FACTORIZACION_L_U_.pdf, diapositiva 13 (ejercicios propuestos).
    # La diapositiva no trae la solución: x calculado con el código y
    # comprobado con A·x = b.
    ejercicios = [
        ([[-3, 2, 1], [-6, 7, 0], [6, -7, -1]], [-8, -3, 5], [4, 3, -2]),
        ([[3, -1, 3], [-6, 6, -7], [9, 13, 3]], [1, -3, 5], [3, -1, -3]),
    ]
    for A, b, x_esperado in ejercicios:
        x = resolver_lu(A, b)
        assert x == pytest.approx(x_esperado, abs=1e-9)
        _assert_A_por_x_da_b(A, x, b, 1e-9)


def test_resolver_lu_semillero_robotica():
    # FACTORIZACION_L_U_.pdf, diapositiva 3 (semillero de robótica).
    # x = (sensores, servomotores, placas).
    A = [[9, 14, 38], [1, 1, 1], [15, 200, 50]]
    b = [410, 25, 2030]
    x = resolver_lu(A, b)
    assert x == pytest.approx([12, 8, 5], abs=1e-9)
    _assert_A_por_x_da_b(A, x, b, 1e-9)
