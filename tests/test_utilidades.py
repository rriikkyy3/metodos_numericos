import numpy as np
import pytest

from utilidades import error_maximo, es_diagonal_dominante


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
