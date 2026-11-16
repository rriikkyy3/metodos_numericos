import numpy as np


def test_producto_matriz_vector():
    a = np.array([[4, 1], [2, 3]])
    x = np.array([1, 2])
    assert (a @ x).tolist() == [6, 8]


def test_suma_enteros():
    assert 2 + 2 == 4
