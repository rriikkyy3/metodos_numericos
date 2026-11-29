import copy

import numpy as np
import pytest

from ejemplos import EJEMPLOS, reordenar
from iterativos import gauss_seidel, jacobi
from lu import factorizar_lu, resolver_lu
from newton2x2 import SISTEMAS, newton_2x2
from utilidades import es_diagonal_dominante


METODOS = ["lu", "jacobi", "gauss_seidel", "sor", "newton"]
CANTIDADES = {"lu": 6, "jacobi": 3, "gauss_seidel": 4, "sor": 6, "newton": 6}

CLAVES_COMUNES = ["titulo", "origen", "enunciado", "nota"]
CLAVES = {
    "lu": {"A", "b"},
    "jacobi": {"A", "b", "orden", "x0", "tolerancia"},
    "gauss_seidel": {"A", "b", "orden", "x0", "tolerancia"},
    "sor": {"A", "b", "orden", "x0", "tolerancia", "w"},
    "newton": {"sistema", "x0", "tolerancia"},
}

# Datos tal como están en las diapositivas. Los resultados que no vienen en el
# material están calculados por Ricardo con los módulos del proyecto; A x = b
# de todos los sistemas lineales está comprobado a mano.

# LU, FACTORIZACION_L_U_.pdf: (A, b, x).
LU = [
    # Diap. 3, semillero de robótica.
    ([[9, 14, 38], [1, 1, 1], [15, 200, 50]], [410, 25, 2030], [12, 8, 5]),
    # Diap. 7: solo factoriza.
    ([[-2, 4, -1], [4, -5, 4], [-6, -3, -14]], None, None),
    # Diap. 8 a 10: x de la diapositiva.
    ([[2, -3, 1], [-4, 9, 2], [6, -12, -2]], [3, 4, -2], [4, 2, 1]),
    # Diap. 11 y 12, muebles. Los coeficientes son los de la diapositiva y la
    # solución tiene una cantidad negativa.
    ([[5, 2, 4], [3, 2, 4], [2, 1, 3]], [300, 240, 180], [30, -15, 45]),
    # Diap. 13, ejercicios propuestos.
    ([[-3, 2, 1], [-6, 7, 0], [6, -7, -1]], [-8, -3, 5], [4, 3, -2]),
    ([[3, -1, 3], [-6, 6, -7], [9, 13, 3]], [1, -3, 5], [3, -1, -3]),
]
L_DIAPOSITIVA_7 = [[1, 0, 0], [-2, 1, 0], [3, -5, 1]]
U_DIAPOSITIVA_7 = [[-2, 4, -1], [0, 3, 2], [0, 0, -1]]

# Transistores (GAUS-SEIDEL.pdf, diap. 15, y GAUS-SEIDEL_SOR.pdf, diap. 8):
# cobre 8x + 2y + z = 960 ; zinc 2x + 6y + z = 510 ; vidrio x + 2y + 5z = 610.
A_TRANSISTORES = [[8, 2, 1], [2, 6, 1], [1, 2, 5]]
B_TRANSISTORES = [960, 510, 610]
X_TRANSISTORES = [99.8039216, 37.2058824, 87.1568627]

# Racks (GAUS-SEIDEL.pdf, diap. 13 y 14): Gauss-Seidel no converge. Los
# coeficientes son los de la diapositiva y la solución, por LU, tiene una
# cantidad negativa.
X_RACKS = [215, 140, -300]

# Jacobi, JACOBI.pdf, diap. 13: (A, b, orden, x0, tolerancia, k, x).
JACOBI = [
    ([[6, -2, 1], [1, 0, 4], [-2, 5, 0]], [4.6, 14.5, 8.7], [0, 2, 1],
     [0, 0, 0], 1e-6, 17, [0.9, 2.1, 3.4]),
    ([[10, 1, 2], [4, 6, -1], [-2, 3, 8]], [3, 9, 51], None,
     [0, 0, 0], 1e-6, 18, [-1, 3, 5]),
    ([[2, 5, -2], [1, -1, -3], [3, -1, 1]], [-6, 6, 4], [2, 0, 1],
     [0, 0, 0], 1e-6, 31, [1, -2, -1]),
]

# Gauss-Seidel, GAUS-SEIDEL.pdf: (A, b, orden, x0, tolerancia, k, x). El
# primero (racks, diap. 13 y 14) no converge: sin k ni x.
GAUSS_SEIDEL = [
    ([[8, 5, 6], [16, 8, 12], [20, 80, 40]], [620, 960, 3500], None,
     [0, 0, 0], 1e-6, None, None),
    # Diap. 15, transistores.
    (A_TRANSISTORES, B_TRANSISTORES, None,
     [0, 0, 0], 1e-6, 9, X_TRANSISTORES),
    # Diap. 16.
    ([[2, 2, -6], [-3, -5, 1], [7, 1, -2]], [-8, -20, 5], [2, 1, 0],
     [0, 0, 0], 1e-6, 8, [1, 4, 3]),
    ([[12, 3, -5], [3, -8, -3], [5, 4, -12]], [1, 1, 3], None,
     [0, 0, 0], 1e-6, 10, [-0.0209281, -0.0318471, -0.2693358]),
]

# SOR, GAUS-SEIDEL_SOR.pdf, diap. 7 y 8: (A, b, orden, x0, tolerancia, w, k, x).
# En el primero, el tercero y el sexto la diapositiva no da w, x0 ni
# tolerancia. El quinto tiene una errata en la diapositiva ("+ 52 = 5"),
# tomada como 5 x3.
SOR = [
    ([[2, 2, -6], [-3, -5, 1], [7, 1, -2]], [-8, -20, 5], [2, 1, 0],
     [0, 0, 0], 1e-6, 1.2, 11, [1, 4, 3]),
    ([[4, 3, 0], [3, 4, -1], [0, -1, 4]], [24, 30, -24], None,
     [1, 1, 1], 1e-7, 1.25, 15, [3, 4, -5]),
    ([[10, 1, 2], [4, 6, -1], [-2, 3, 8]], [3, 9, 51], None,
     [0, 0, 0], 1e-6, 1.2, 25, [-1, 3, 5]),
    ([[4, 1, -1], [-1, 3, 1], [2, 2, 5]], [12, -8, 14], None,
     [1, 1, 1], 0.02, 1.2, 7, [4, -2, 2]),
    ([[3, 1, 1], [3, 3, 1], [1, 1, 5]], [4, 0, 5], None,
     [0, 0, 0], 0.01, 1.2, 5, [1.6428571, -2, 1.0714286]),
    # Diap. 8, transistores.
    (A_TRANSISTORES, B_TRANSISTORES, None,
     [0, 0, 0], 1e-6, 1.2, 14, X_TRANSISTORES),
]
# El cuarto y el quinto paran con una tolerancia amplia (0.02 y 0.01).
SOR_TOLERANCIA_AMPLIA = [3, 4]

# Newton, NEWTON-RAPHSON_2X2.pdf: (k, x) de cada entrada de SISTEMAS, con
# tolerancia 1e-6. Son los valores de tests/test_newton2x2.py; el sexto
# (balizas) parte de (1, 3).
NEWTON = [
    (4, [2, 3]),
    (5, [1.35169755, 1.46944304]),
    (5, [3.10220960, 0.85439677]),
    (5, [1.00416874, 1.72963729]),
    (5, [0, np.pi / 4]),
    (4, [1.15051876, 3.41120310]),
]

# Los únicos ejemplos con orden: (metodo, posición).
CON_ORDEN = [("jacobi", 0), ("jacobi", 2), ("gauss_seidel", 2), ("sor", 0)]


def _assert_filas(matriz, esperada, tol):
    """pytest.approx no admite listas anidadas: compara fila por fila."""
    assert len(matriz) == len(esperada)
    for fila, fila_esperada in zip(matriz, esperada):
        assert fila == pytest.approx(fila_esperada, abs=tol)


def _assert_A_por_x_da_b(A, x, b, tol):
    np.testing.assert_allclose(np.array(A) @ np.array(x), np.array(b), rtol=0, atol=tol)


def _sistema(ejemplo):
    """A y b del ejemplo, reordenados si tiene orden."""
    if ejemplo["orden"] is None:
        return ejemplo["A"], ejemplo["b"]
    return reordenar(ejemplo["A"], ejemplo["b"], ejemplo["orden"])


def _assert_datos(ejemplo, A, b, orden, x0, tolerancia):
    titulo = ejemplo["titulo"]
    assert ejemplo["A"] == A, titulo
    assert ejemplo["b"] == b, titulo
    assert ejemplo["orden"] == orden, titulo
    assert ejemplo["x0"] == x0, titulo
    assert ejemplo["tolerancia"] == tolerancia, titulo


def _assert_parada(historial, ejemplo, k_esperado, x_esperado, tol):
    titulo = ejemplo["titulo"]
    k, x, error = historial[-1]
    assert k == k_esperado, titulo
    assert len(historial) == k_esperado + 1, titulo
    assert error < ejemplo["tolerancia"], titulo
    assert x == pytest.approx(x_esperado, abs=tol), titulo


def _historial_sor(ejemplo):
    A, b = _sistema(ejemplo)
    return gauss_seidel(A, b, ejemplo["x0"], ejemplo["tolerancia"], w=ejemplo["w"])


# reordenar. A y b de JACOBI.pdf, diap. 13.
def test_reordenar_jacobi_diapositiva_13():
    A = [[6, -2, 1], [1, 0, 4], [-2, 5, 0]]
    b = [4.6, 14.5, 8.7]
    A2, b2 = reordenar(A, b, [0, 2, 1])
    assert A2 == [[6, -2, 1], [-2, 5, 0], [1, 0, 4]]
    assert b2 == [4.6, 8.7, 14.5]


def test_reordenar_devuelve_listas_nuevas():
    A = [[6, -2, 1], [1, 0, 4], [-2, 5, 0]]
    b = [4.6, 14.5, 8.7]
    for orden in [[0, 1, 2], [0, 2, 1]]:
        A2, b2 = reordenar(A, b, orden)
        assert type(A2) is list
        assert type(b2) is list
        assert A2 is not A
        assert b2 is not b
        # Cada fila es una copia: cambiar A2 no cambia A.
        for fila2, i in zip(A2, orden, strict=True):
            assert type(fila2) is list
            assert fila2 == A[i]
            assert fila2 is not A[i]
    A2, b2 = reordenar(A, b, [0, 1, 2])
    assert A2 == A
    assert b2 == b


def test_reordenar_no_modifica_entradas():
    A = [[6, -2, 1], [1, 0, 4], [-2, 5, 0]]
    b = [4.6, 14.5, 8.7]
    orden = [0, 2, 1]
    A_antes, b_antes, orden_antes = copy.deepcopy(A), list(b), list(orden)
    reordenar(A, b, orden)
    assert A == A_antes
    assert b == b_antes
    assert orden == orden_antes


# Estructura de EJEMPLOS.
def test_ejemplos_metodos_y_cantidades():
    assert type(EJEMPLOS) is dict
    assert set(EJEMPLOS) == set(METODOS)
    for metodo in METODOS:
        assert type(EJEMPLOS[metodo]) is list, metodo
        assert len(EJEMPLOS[metodo]) == CANTIDADES[metodo], metodo
        assert all(type(ejemplo) is dict for ejemplo in EJEMPLOS[metodo]), metodo


def test_ejemplos_claves_comunes():
    for metodo in METODOS:
        for i, ejemplo in enumerate(EJEMPLOS[metodo]):
            for clave in CLAVES_COMUNES:
                assert type(ejemplo[clave]) is str, (metodo, i, clave)
            assert ejemplo["titulo"].strip() != "", (metodo, i)
            assert ejemplo["origen"].strip() != "", (metodo, i)


def test_ejemplos_claves_y_tipos_por_metodo():
    # Se admiten claves extra.
    for metodo in METODOS:
        for ejemplo in EJEMPLOS[metodo]:
            assert CLAVES[metodo] <= set(ejemplo), ejemplo["titulo"]

    for metodo in ["lu", "jacobi", "gauss_seidel", "sor"]:
        for i, ejemplo in enumerate(EJEMPLOS[metodo]):
            titulo = ejemplo["titulo"]
            A, b = ejemplo["A"], ejemplo["b"]
            n = len(A)
            assert type(A) is list, titulo
            assert all(type(fila) is list and len(fila) == n for fila in A), titulo
            if metodo == "lu" and i == 1:
                # El ejemplo que solo factoriza.
                assert b is None, titulo
            else:
                assert type(b) is list, titulo
                assert len(b) == n, titulo

    for metodo in ["jacobi", "gauss_seidel", "sor"]:
        for ejemplo in EJEMPLOS[metodo]:
            titulo = ejemplo["titulo"]
            n = len(ejemplo["A"])
            orden = ejemplo["orden"]
            if orden is not None:
                assert type(orden) is list, titulo
                assert sorted(orden) == list(range(n)), titulo
            assert type(ejemplo["x0"]) is list, titulo
            assert len(ejemplo["x0"]) == n, titulo
            assert type(ejemplo["tolerancia"]) is float, titulo
            assert ejemplo["tolerancia"] > 0, titulo

    for ejemplo in EJEMPLOS["sor"]:
        assert 0 < ejemplo["w"] < 2, ejemplo["titulo"]

    for ejemplo in EJEMPLOS["newton"]:
        titulo = ejemplo["titulo"]
        assert type(ejemplo["sistema"]) is int, titulo
        assert 0 <= ejemplo["sistema"] < len(SISTEMAS), titulo
        assert type(ejemplo["x0"]) is list, titulo
        assert len(ejemplo["x0"]) == 2, titulo
        assert type(ejemplo["tolerancia"]) is float, titulo
        assert ejemplo["tolerancia"] > 0, titulo


# Datos de cada ejemplo, tal como están en las diapositivas.
def test_ejemplos_lu_datos():
    for ejemplo, (A, b, _) in zip(EJEMPLOS["lu"], LU, strict=True):
        assert ejemplo["A"] == A, ejemplo["titulo"]
        assert ejemplo["b"] == b, ejemplo["titulo"]


def test_ejemplos_jacobi_datos():
    for ejemplo, (A, b, orden, x0, tolerancia, _, _) in zip(
        EJEMPLOS["jacobi"], JACOBI, strict=True
    ):
        _assert_datos(ejemplo, A, b, orden, x0, tolerancia)


def test_ejemplos_gauss_seidel_datos():
    for ejemplo, (A, b, orden, x0, tolerancia, _, _) in zip(
        EJEMPLOS["gauss_seidel"], GAUSS_SEIDEL, strict=True
    ):
        _assert_datos(ejemplo, A, b, orden, x0, tolerancia)


def test_ejemplos_sor_datos():
    for ejemplo, (A, b, orden, x0, tolerancia, w, _, _) in zip(
        EJEMPLOS["sor"], SOR, strict=True
    ):
        _assert_datos(ejemplo, A, b, orden, x0, tolerancia)
        assert ejemplo["w"] == w, ejemplo["titulo"]


def test_ejemplos_newton_datos():
    # Uno por cada entrada de SISTEMAS, en su orden y con su x0. El sexto no
    # tiene x0 en SISTEMAS: parte de (1, 3).
    assert len(EJEMPLOS["newton"]) == len(SISTEMAS)
    for i, ejemplo in enumerate(EJEMPLOS["newton"]):
        titulo = ejemplo["titulo"]
        assert ejemplo["sistema"] == i, titulo
        assert ejemplo["tolerancia"] == 1e-6, titulo
        x0_sistema = SISTEMAS[i][3]
        if x0_sistema is None:
            assert ejemplo["x0"] == [1, 3], titulo
        else:
            assert ejemplo["x0"] == pytest.approx(x0_sistema, abs=1e-12), titulo
    assert SISTEMAS[5][3] is None


# Resultados: cada ejemplo, resuelto con los datos del catálogo.
def test_ejemplos_lu_resuelven():
    resueltos = 0
    for ejemplo, (_, _, x_esperado) in zip(EJEMPLOS["lu"], LU, strict=True):
        if x_esperado is None:
            continue
        x = resolver_lu(ejemplo["A"], ejemplo["b"])
        assert x == pytest.approx(x_esperado, abs=1e-9), ejemplo["titulo"]
        _assert_A_por_x_da_b(ejemplo["A"], x, ejemplo["b"], 1e-9)
        resueltos += 1
    assert resueltos == 5


def test_ejemplo_lu_diapositiva_7_solo_factoriza():
    ejemplo = EJEMPLOS["lu"][1]
    assert ejemplo["b"] is None
    L, U = factorizar_lu(ejemplo["A"])
    _assert_filas(L, L_DIAPOSITIVA_7, 1e-12)
    _assert_filas(U, U_DIAPOSITIVA_7, 1e-12)


def test_ejemplos_jacobi_convergen():
    for ejemplo, (_, _, _, _, _, k, x) in zip(EJEMPLOS["jacobi"], JACOBI, strict=True):
        A, b = _sistema(ejemplo)
        historial = jacobi(A, b, ejemplo["x0"], ejemplo["tolerancia"])
        _assert_parada(historial, ejemplo, k, x, 1e-5)


def test_ejemplos_gauss_seidel_convergen():
    # Sin el primero (racks), que no converge.
    casos = list(zip(EJEMPLOS["gauss_seidel"], GAUSS_SEIDEL, strict=True))[1:]
    assert len(casos) == 3
    for ejemplo, (_, _, _, _, _, k, x) in casos:
        A, b = _sistema(ejemplo)
        historial = gauss_seidel(A, b, ejemplo["x0"], ejemplo["tolerancia"])
        _assert_parada(historial, ejemplo, k, x, 1e-5)


def test_ejemplo_racks_no_converge_y_lu_lo_resuelve():
    ejemplo = EJEMPLOS["gauss_seidel"][0]
    A, b = _sistema(ejemplo)
    historial = gauss_seidel(A, b, ejemplo["x0"], ejemplo["tolerancia"])
    k, _, error = historial[-1]
    assert k == 100
    assert len(historial) == 101
    assert not error < ejemplo["tolerancia"]

    x = resolver_lu(ejemplo["A"], ejemplo["b"])
    assert x == pytest.approx(X_RACKS, abs=1e-9)
    _assert_A_por_x_da_b(ejemplo["A"], x, ejemplo["b"], 1e-9)


def test_ejemplos_sor_convergen():
    casos = [
        (ejemplo, fila)
        for i, (ejemplo, fila) in enumerate(zip(EJEMPLOS["sor"], SOR, strict=True))
        if i not in SOR_TOLERANCIA_AMPLIA
    ]
    assert len(casos) == 4
    for ejemplo, (_, _, _, _, _, _, k, x) in casos:
        _assert_parada(_historial_sor(ejemplo), ejemplo, k, x, 1e-5)


def test_ejemplos_sor_tolerancia_amplia():
    for i in SOR_TOLERANCIA_AMPLIA:
        ejemplo = EJEMPLOS["sor"][i]
        _, _, _, _, _, _, k, x = SOR[i]
        _assert_parada(_historial_sor(ejemplo), ejemplo, k, x, 0.01)


def test_ejemplos_newton_convergen():
    for ejemplo, (k, x) in zip(EJEMPLOS["newton"], NEWTON, strict=True):
        _, F, J, _ = SISTEMAS[ejemplo["sistema"]]
        historial = newton_2x2(F, J, ejemplo["x0"], ejemplo["tolerancia"])
        _assert_parada(historial, ejemplo, k, x, 1e-7)


# Reordenamiento: comprobado a mano en los cuatro.
def test_ejemplos_con_orden_son_dominantes_al_reordenar():
    for metodo, i in CON_ORDEN:
        ejemplo = EJEMPLOS[metodo][i]
        assert not es_diagonal_dominante(ejemplo["A"]), ejemplo["titulo"]
        A2, _ = reordenar(ejemplo["A"], ejemplo["b"], ejemplo["orden"])
        assert es_diagonal_dominante(A2), ejemplo["titulo"]


def test_ejemplos_solo_cuatro_tienen_orden():
    con_orden = [
        (metodo, i)
        for metodo in ["jacobi", "gauss_seidel", "sor"]
        for i, ejemplo in enumerate(EJEMPLOS[metodo])
        if ejemplo["orden"] is not None
    ]
    assert con_orden == CON_ORDEN
