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


# Desarrollo paso a paso de Doolittle (argumento pasos). Cada paso es una
# operación de fila f_q += lam * f_p, con fila = q y pivote = p en base 0.
# Las matrices intermedias de las diapositivas 7 y 8 a 10 de
# FACTORIZACION_L_U_.pdf están calculadas a mano.
A_DIAPOSITIVA_7 = [[-2, 4, -1], [4, -5, 4], [-6, -3, -14]]
A_DIAPOSITIVAS_8_A_10 = [[2, -3, 1], [-4, 9, 2], [6, -12, -2]]


def _pasos_de(A, variante="doolittle"):
    pasos = []
    factorizar_lu(A, variante, pasos=pasos)
    return pasos


def test_doolittle_pasos_diapositiva_7_operaciones():
    pasos = _pasos_de(A_DIAPOSITIVA_7)
    assert [(paso["fila"], paso["pivote"]) for paso in pasos] == [(1, 0), (2, 0), (2, 1)]
    assert [paso["lam"] for paso in pasos] == pytest.approx([2, -3, 5], abs=1e-12)


def test_doolittle_pasos_diapositiva_7_matrices():
    # La L de cada paso ya incluye el multiplicador de ese paso.
    esperadas = [
        ([[-2, 4, -1], [0, 3, 2], [-6, -3, -14]], [[1, 0, 0], [-2, 1, 0], [0, 0, 1]]),
        ([[-2, 4, -1], [0, 3, 2], [0, -15, -11]], [[1, 0, 0], [-2, 1, 0], [3, 0, 1]]),
        ([[-2, 4, -1], [0, 3, 2], [0, 0, -1]], [[1, 0, 0], [-2, 1, 0], [3, -5, 1]]),
    ]
    pasos = _pasos_de(A_DIAPOSITIVA_7)
    assert len(pasos) == 3
    for paso, (U, L) in zip(pasos, esperadas):
        _assert_filas(paso["U"], U, 1e-12)
        _assert_filas(paso["L"], L, 1e-12)


def test_doolittle_pasos_diapositivas_8_a_10():
    esperadas = [
        [[2, -3, 1], [0, 3, 4], [6, -12, -2]],
        [[2, -3, 1], [0, 3, 4], [0, -3, -5]],
        [[2, -3, 1], [0, 3, 4], [0, 0, -1]],
    ]
    pasos = _pasos_de(A_DIAPOSITIVAS_8_A_10)
    assert [paso["lam"] for paso in pasos] == pytest.approx([2, -3, 1], abs=1e-12)
    for paso, U in zip(pasos, esperadas, strict=True):
        _assert_filas(paso["U"], U, 1e-12)


def test_doolittle_pasos_cantidad():
    # Una operación por cada elemento bajo la diagonal: 3 en 3x3 y 1 en 2x2.
    assert len(_pasos_de(A_CHAPRA)) == 3
    pasos = _pasos_de(A_2X2)
    assert len(pasos) == 1
    assert pasos[0]["lam"] == pytest.approx(-1.5, abs=1e-12)


def test_doolittle_pasos_claves_y_tipos():
    # Se admiten claves extra.
    pasos = _pasos_de(A_CHAPRA)
    assert len(pasos) == 3
    for paso in pasos:
        assert type(paso) is dict
        assert {"fila", "pivote", "lam", "U", "L"} <= set(paso)
        assert type(paso["fila"]) is int
        assert type(paso["pivote"]) is int
        assert type(paso["lam"]) is float
        for M in (paso["U"], paso["L"]):
            assert type(M) is list
            for fila in M:
                assert type(fila) is list
                assert all(type(v) is float for v in fila)


def test_doolittle_pasos_chapra_cada_operacion():
    # La fila q nueva es la anterior más lam por la fila p; las demás no
    # cambian. La U anterior al primer paso es A.
    n = len(A_CHAPRA)
    anterior = A_CHAPRA
    pasos = _pasos_de(A_CHAPRA)
    assert [(paso["fila"], paso["pivote"]) for paso in pasos] == [(1, 0), (2, 0), (2, 1)]
    for paso in pasos:
        q, p, lam = paso["fila"], paso["pivote"], paso["lam"]
        for i in range(n):
            if i == q:
                esperada = [anterior[q][j] + lam * anterior[p][j] for j in range(n)]
                assert paso["U"][i] == pytest.approx(esperada, abs=1e-12)
            else:
                assert paso["U"][i] == anterior[i]
        assert paso["L"][q][p] == pytest.approx(-lam, abs=1e-12)
        anterior = paso["U"]


def test_doolittle_pasos_son_copias_independientes():
    pasos = []
    L, U = factorizar_lu(A_CHAPRA, pasos=pasos)
    assert len(pasos) == 3
    matrices = [L, U]
    for paso in pasos:
        matrices += [paso["L"], paso["U"]]
    assert len({id(M) for M in matrices}) == len(matrices)
    filas = [fila for M in matrices for fila in M]
    assert len({id(fila) for fila in filas}) == len(filas)

    # Modificar un paso no cambia el resultado ni los demás pasos.
    L_antes, U_antes = copy.deepcopy(L), copy.deepcopy(U)
    primero_antes = copy.deepcopy(pasos[0])
    pasos[-1]["U"][0][0] = 99.0
    pasos[-1]["L"][2][1] = 99.0
    assert L == L_antes
    assert U == U_antes
    assert pasos[0] == primero_antes


def test_doolittle_ultimo_paso_coincide_con_el_resultado():
    for A in [A_CHAPRA, A_DIAPOSITIVA_7]:
        pasos = []
        L, U = factorizar_lu(A, pasos=pasos)
        assert pasos[-1]["U"] == U
        assert pasos[-1]["L"] == L


def test_factorizar_lu_mismo_resultado_con_y_sin_pasos():
    for variante in ["doolittle", "crout"]:
        for A in [A_CHAPRA, A_DIAPOSITIVA_7]:
            assert factorizar_lu(A, variante, pasos=[]) == factorizar_lu(A, variante), variante
            assert factorizar_lu(A, variante, pasos=None) == factorizar_lu(A, variante), variante


def test_crout_no_agrega_pasos():
    assert _pasos_de(A_CHAPRA, "crout") == []


def test_factorizar_lu_pasos_se_agregan_al_final():
    # La lista no se vacía: lo que ya tenía sigue primero.
    pasos = ["previo"]
    factorizar_lu(A_CHAPRA, pasos=pasos)
    assert len(pasos) == 4
    assert pasos[0] == "previo"
    assert [(paso["fila"], paso["pivote"]) for paso in pasos[1:]] == [(1, 0), (2, 0), (2, 1)]


def test_doolittle_pasos_multiplicador_cero_sin_signo():
    # Con un cero bajo la diagonal, lam = -0 / 2: debe quedar 0.0 y no -0.0.
    pasos = _pasos_de([[2, 1, 0], [0, 3, 1], [4, 1, 5]])
    assert (pasos[0]["fila"], pasos[0]["pivote"]) == (1, 0)
    assert pasos[0]["lam"] == 0
    assert str(pasos[0]["lam"]) == "0.0"
