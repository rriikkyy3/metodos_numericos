import math

import numpy as np
import pytest

from newton2x2 import (
    SISTEMAS,
    f_cuaderno,
    f_ejercicio_1,
    f_ejercicio_2,
    f_ejercicio_3,
    f_ejercicio_4,
    f_ejercicio_5,
    inversa_2x2,
    jacobiano_cuaderno,
    jacobiano_ejercicio_1,
    jacobiano_ejercicio_2,
    jacobiano_ejercicio_3,
    jacobiano_ejercicio_4,
    jacobiano_ejercicio_5,
    newton_2x2,
)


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


# Casos de clase: diapositivas del profesor, NEWTON-RAPHSON_2X2.pdf.
def test_cuaderno_valores_diapositiva_7():
    # NEWTON-RAPHSON_2X2.pdf, diapositivas 6 y 7: F y J en x1 redondeado.
    assert f_cuaderno(2.036, 2.8439) == pytest.approx([-0.0645, -4.7560], abs=5e-5)
    _assert_filas(
        jacobiano_cuaderno(2.036, 2.8439), [[6.9159, 2.036], [24.2633, 35.7410]], 1e-4
    )


def test_newton_cuaderno_iteraciones_diapositivas_6_y_7():
    # NEWTON-RAPHSON_2X2.pdf, diapositivas 6 y 7. La tolerancia de
    # k = 2 es amplia: la diapositiva redondea x1 a 4 decimales antes de seguir.
    historial = newton_2x2(f_cuaderno, jacobiano_cuaderno, X0_CUADERNO, 1e-12, max_iteraciones=2)
    assert historial[1][1] == pytest.approx([2.036, 2.8439], abs=5e-5)
    assert historial[2][1] == pytest.approx([1.999, 3.0022], abs=5e-4)


# Ejercicios de NEWTON-RAPHSON_2X2.pdf, diapositivas 10 y 11:
#   1. x^2 + y^3 - 5 ; x sen(x) - y cos(x) - 1
#   2. ln(xy) + x^2 y^2 - 8 ; x^2 - y^3 - 9
#   3. x^2 + y^2 - 4 ; e^x - y - 1
#   4. 2 cos(x) - raiz(2) cos(y) - 1 ; 2 sen(x) - raiz(2) sen(y) + 1
#   5. x^2 + y^2 - 3.6^2 ; (x - 5)^2 + (y - 2)^2 - 4.1^2
# Cada fila: (F, J, x0 de la diapositiva, k = 1, solución). k = 1 y solución
# calculados con newton_2x2 por Ricardo, sin fuente externa, con tolerancia
# 1e-6: los cuatro se detienen en k = 5. El k = 1 del ejercicio 3 está
# recalculado a mano: det = -2 - 2e, dx = -0.07576569, dy = -0.92423431.
EJERCICIOS_1_A_4 = [
    (f_ejercicio_1, jacobiano_ejercicio_1, [1, 1],
     [1.47964375, 1.68023750], [1.35169755, 1.46944304]),
    (f_ejercicio_2, jacobiano_ejercicio_2, [2, 2],
     [2.38585026, 1.04528342], [3.10220960, 0.85439677]),
    (f_ejercicio_3, jacobiano_ejercicio_3, [1, 1],
     [1.07576569, 1.92423431], [1.00416874, 1.72963729]),
    (f_ejercicio_4, jacobiano_ejercicio_4, [math.pi / 9, math.pi / 6],
     [-0.19622216, 0.48451085], [0.0, math.pi / 4]),
]

# Ejercicio 5: dos circunferencias, sin x0 en la diapositiva. Cada fila:
# (punto inicial, punto de corte). Los dos se detienen en k = 4.
CORTES_EJERCICIO_5 = [
    ([1, 3], [1.15051876, 3.41120310]),
    ([3, -2], [3.18568814, -1.67672034]),
]


def _jacobiano_numerico(F, x, y, h=1e-6):
    """Diferencias finitas centradas de F en (x, y)."""
    x_mas, x_menos = F(x + h, y), F(x - h, y)
    y_mas, y_menos = F(x, y + h), F(x, y - h)
    return [
        [(x_mas[i] - x_menos[i]) / (2 * h), (y_mas[i] - y_menos[i]) / (2 * h)]
        for i in range(2)
    ]


def test_f_ejercicios_en_x0_a_mano():
    # Valores calculados a mano, sin pasar por el código.
    assert f_ejercicio_1(1, 1) == pytest.approx([-3, math.sin(1) - math.cos(1) - 1], abs=1e-12)
    assert f_ejercicio_2(2, 2) == pytest.approx([math.log(4) + 8, -13], abs=1e-12)
    assert f_ejercicio_3(1, 1) == pytest.approx([-2, math.e - 2], abs=1e-12)
    # 1 + 9 - 12.96 ; 16 + 1 - 16.81.
    assert f_ejercicio_5(1, 3) == pytest.approx([-2.96, 0.19], abs=1e-12)


def test_f_ejercicios_se_anulan_en_la_solucion():
    soluciones = [(F, solucion) for F, _, _, _, solucion in EJERCICIOS_1_A_4[:3]]
    soluciones += [(f_ejercicio_5, corte) for _, corte in CORTES_EJERCICIO_5]
    for F, (x, y) in soluciones:
        assert F(x, y) == pytest.approx([0, 0], abs=1e-6)


def test_f_ejercicio_4_exacto_en_0_pi_cuartos():
    # 2 - raiz(2) * raiz(2) / 2 - 1 = 0 ; 0 - raiz(2) * raiz(2) / 2 + 1 = 0.
    assert f_ejercicio_4(0, math.pi / 4) == pytest.approx([0, 0], abs=1e-12)


def test_jacobianos_coinciden_con_diferencias_finitas():
    # En el x0 y en la solución. El ejercicio 5 no tiene x0: en sus dos
    # puntos iniciales y en sus dos puntos de corte.
    casos = [(f_cuaderno, jacobiano_cuaderno, [X0_CUADERNO, [2, 3]])]
    casos += [(F, J, [x0, solucion]) for F, J, x0, _, solucion in EJERCICIOS_1_A_4]
    puntos_5 = [inicio for inicio, _ in CORTES_EJERCICIO_5]
    puntos_5 += [corte for _, corte in CORTES_EJERCICIO_5]
    casos.append((f_ejercicio_5, jacobiano_ejercicio_5, puntos_5))
    for F, J, puntos in casos:
        for x, y in puntos:
            _assert_filas(J(x, y), _jacobiano_numerico(F, x, y), 1e-5)


def test_newton_ejercicios_iteracion_1():
    for F, J, x0, x1, _ in EJERCICIOS_1_A_4:
        historial = newton_2x2(F, J, x0, 1e-12, max_iteraciones=1)
        assert len(historial) == 2
        assert historial[1][1] == pytest.approx(x1, abs=1e-8)


def test_newton_ejercicios_convergen_en_k_5():
    for F, J, x0, _, solucion in EJERCICIOS_1_A_4:
        historial = newton_2x2(F, J, x0, 1e-6)
        k, x, error = historial[-1]
        assert k == 5
        assert len(historial) == 6
        assert error < 1e-6
        assert x == pytest.approx(solucion, abs=1e-7)


def test_newton_ejercicio_5_dos_puntos_de_corte():
    for inicio, corte in CORTES_EJERCICIO_5:
        historial = newton_2x2(f_ejercicio_5, jacobiano_ejercicio_5, inicio, 1e-6)
        k, x, error = historial[-1]
        assert k == 4
        assert len(historial) == 5
        assert error < 1e-6
        assert x == pytest.approx(corte, abs=1e-7)


def test_f_ejercicio_2_xy_no_positivo_lanza_error():
    # ln(xy) no existe si xy <= 0.
    for x, y in [(0, 1), (1, 0), (-1, 1), (1, -1)]:
        with pytest.raises(ValueError):
            f_ejercicio_2(x, y)


def test_f_ejercicio_2_acepta_xy_positivo_con_negativos():
    # La condición es xy <= 0, no x <= 0: ln(1) + 1 - 8 = -7 ; 1 + 1 - 9 = -7.
    assert f_ejercicio_2(-1, -1) == pytest.approx([-7, -7], abs=1e-12)


# SISTEMAS: (descripcion, F, J, x0), el cuaderno primero y los ejercicios 1 a 5
# después.
def test_sistemas_seis_entradas_y_tipos():
    funciones = [
        (f_cuaderno, jacobiano_cuaderno),
        (f_ejercicio_1, jacobiano_ejercicio_1),
        (f_ejercicio_2, jacobiano_ejercicio_2),
        (f_ejercicio_3, jacobiano_ejercicio_3),
        (f_ejercicio_4, jacobiano_ejercicio_4),
        (f_ejercicio_5, jacobiano_ejercicio_5),
    ]
    assert type(SISTEMAS) is list
    assert len(SISTEMAS) == 6
    for sistema, (F_esperada, J_esperado) in zip(SISTEMAS, funciones):
        assert type(sistema) is tuple
        assert len(sistema) == 4
        descripcion, F, J, x0 = sistema
        assert type(descripcion) is str
        assert descripcion.strip() != ""
        assert F is F_esperada
        assert J is J_esperado
        if x0 is not None:
            assert type(x0) is list
            assert len(x0) == 2


def test_sistemas_x0_de_la_diapositiva():
    x0_esperados = [[1.5, 3.5], [1, 1], [2, 2], [1, 1], [math.pi / 9, math.pi / 6]]
    for (_, _, _, x0), x0_esperado in zip(SISTEMAS, x0_esperados):
        assert x0 == pytest.approx(x0_esperado, abs=1e-12)
    assert len(SISTEMAS) == 6
    assert SISTEMAS[5][3] is None


def test_sistemas_cada_x0_converge_a_su_solucion():
    soluciones = [[2, 3]] + [solucion for _, _, _, _, solucion in EJERCICIOS_1_A_4]
    con_x0 = [sistema for sistema in SISTEMAS if sistema[3] is not None]
    assert len(con_x0) == 5
    for (_, F, J, x0), solucion in zip(con_x0, soluciones):
        _, x, error = newton_2x2(F, J, x0, 1e-6)[-1]
        assert error < 1e-6
        assert x == pytest.approx(solucion, abs=1e-7)


# Corte por valores no finitos: si algun componente del punto nuevo es inf o
# nan, el error de esa fila es inf y la iteracion se detiene ahi. Los dos
# primeros, confirmados por Ricardo con su implementacion.
def test_newton_se_detiene_con_error_infinito():
    # f1 = 1e-200 x - 1e200 ; f2 = y, desde (1, 1). La inversa de J tiene
    # 1e200 y f1 vale -1e200: el paso en x desborda y x1 = (inf, 0).
    def F(x, y):
        return [1e-200 * x - 1e200, y]

    def J(x, y):
        return [[1e-200, 0.0], [0.0, 1.0]]

    historial = newton_2x2(F, J, [1, 1], 1e-6)
    assert len(historial) == 2
    k, x, error = historial[-1]
    assert k == 1
    assert x[0] == math.inf
    assert error == math.inf


def test_newton_se_detiene_con_nan_en_el_paso():
    # f2 es inf - inf = nan y J es la identidad, desde (2, 1): x1 = (nan, nan).
    def F(x, y):
        return [x - 1, 1e308 * y * 10 - 1e308 * y * 10]

    def J(x, y):
        return [[1.0, 0.0], [0.0, 1.0]]

    historial = newton_2x2(F, J, [2, 1], 1e-6)
    assert len(historial) == 2
    k, x, error = historial[-1]
    assert k == 1
    assert math.isnan(x[0])
    assert math.isnan(x[1])
    assert error == math.inf


def test_newton_nan_en_x_no_es_convergencia():
    # J tiene un elemento que desborda: det = inf y la inversa es
    # [[0, 0], [0, inf / inf]]. Desde (1, 2), x no se mueve e y pasa a nan:
    # sin el corte, max(0.0, nan) da 0 y se da por convergido.
    def F(x, y):
        return [x - 1, y - 1]

    def J(x, y):
        return [[1e308 * 10, 0.0], [0.0, 1.0]]

    historial = newton_2x2(F, J, [1, 2], 1e-6)
    assert len(historial) == 2
    k, x, error = historial[-1]
    assert k == 1
    assert x[0] == pytest.approx(1.0, abs=1e-12)
    assert math.isnan(x[1])
    assert error == math.inf
