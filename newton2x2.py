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
        historial.append((k, x_nuevo, error))
        if error < tolerancia:
            break
        x = x_nuevo
    return historial
