import math


def f_cuaderno(x, y):
    f1 = x**2 + x * y - 10
    f2 = y + 3 * x * y**2 - 57
    return [f1, f2]


def jacobiano_cuaderno(x, y):
    return [[2 * x + y, x], [3 * y**2, 1 + 6 * x * y]]


def inversa_2x2(M):
    a, b = float(M[0][0]), float(M[0][1])
    c, d = float(M[1][0]), float(M[1][1])
    det = a * d - b * c
    if det == 0:
        raise ValueError("La matriz no tiene inversa: su determinante es cero.")
    return [[d / det, -b / det], [-c / det, a / det]]


def newton_2x2(F, J, x0, tolerancia, max_iteraciones=100):
    x = [float(x0[0]), float(x0[1])]
    historial = [(0, x, None)]
    for k in range(1, max_iteraciones + 1):
        f = F(x[0], x[1])
        inversa = inversa_2x2(J(x[0], x[1]))
        dx = inversa[0][0] * f[0] + inversa[0][1] * f[1]
        dy = inversa[1][0] * f[0] + inversa[1][1] * f[1]
        x_nuevo = [float(x[0] - dx), float(x[1] - dy)]
        error = max(abs(x_nuevo[0] - x[0]), abs(x_nuevo[1] - x[1]))
        if not (math.isfinite(x_nuevo[0]) and math.isfinite(x_nuevo[1])):
            error = math.inf
        historial.append((k, x_nuevo, error))
        if error < tolerancia or not math.isfinite(error):
            break
        x = x_nuevo
    return historial


def f_ejercicio_1(x, y):
    f1 = x**2 + y**3 - 5
    f2 = x * math.sin(x) - y * math.cos(x) - 1
    return [f1, f2]


def jacobiano_ejercicio_1(x, y):
    return [
        [2 * x, 3 * y**2],
        [math.sin(x) + x * math.cos(x) + y * math.sin(x), -math.cos(x)],
    ]


def f_ejercicio_2(x, y):
    if x * y <= 0:
        raise ValueError("ln(xy) no está definido: el producto xy debe ser positivo.")
    f1 = math.log(x * y) + x**2 * y**2 - 8
    f2 = x**2 - y**3 - 9
    return [f1, f2]


def jacobiano_ejercicio_2(x, y):
    return [
        [1 / x + 2 * x * y**2, 1 / y + 2 * x**2 * y],
        [2 * x, -3 * y**2],
    ]


def f_ejercicio_3(x, y):
    f1 = x**2 + y**2 - 4
    f2 = math.exp(x) - y - 1
    return [f1, f2]


def jacobiano_ejercicio_3(x, y):
    return [[2 * x, 2 * y], [math.exp(x), -1.0]]


def f_ejercicio_4(x, y):
    f1 = 2 * math.cos(x) - math.sqrt(2) * math.cos(y) - 1
    f2 = 2 * math.sin(x) - math.sqrt(2) * math.sin(y) + 1
    return [f1, f2]


def jacobiano_ejercicio_4(x, y):
    return [
        [-2 * math.sin(x), math.sqrt(2) * math.sin(y)],
        [2 * math.cos(x), -math.sqrt(2) * math.cos(y)],
    ]


def f_ejercicio_5(x, y):
    f1 = x**2 + y**2 - 3.6**2
    f2 = (x - 5) ** 2 + (y - 2) ** 2 - 4.1**2
    return [f1, f2]


def jacobiano_ejercicio_5(x, y):
    return [[2 * x, 2 * y], [2 * (x - 5), 2 * (y - 2)]]


SISTEMAS = [
    (
        "x^2 + xy - 10 = 0 ; y + 3xy^2 - 57 = 0",
        f_cuaderno,
        jacobiano_cuaderno,
        [1.5, 3.5],
    ),
    (
        "x^2 + y^3 = 5 ; x sen(x) - y cos(x) - 1 = 0",
        f_ejercicio_1,
        jacobiano_ejercicio_1,
        [1.0, 1.0],
    ),
    (
        "ln(xy) + x^2 y^2 = 8 ; x^2 - y^3 = 9",
        f_ejercicio_2,
        jacobiano_ejercicio_2,
        [2.0, 2.0],
    ),
    (
        "x^2 + y^2 = 4 ; e^x - y = 1",
        f_ejercicio_3,
        jacobiano_ejercicio_3,
        [1.0, 1.0],
    ),
    (
        "2 cos(x) - raiz(2) cos(y) = 1 ; 2 sen(x) - raiz(2) sen(y) = -1 (radianes)",
        f_ejercicio_4,
        jacobiano_ejercicio_4,
        [math.pi / 9, math.pi / 6],
    ),
    (
        "x^2 + y^2 = 3.6^2 ; (x - 5)^2 + (y - 2)^2 = 4.1^2",
        f_ejercicio_5,
        jacobiano_ejercicio_5,
        None,
    ),
]
