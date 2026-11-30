import math

from utilidades import error_maximo


def _revisar_diagonal(A):
    for i in range(len(A)):
        if A[i][i] == 0:
            raise ValueError(
                f"Cero en la diagonal, fila {i + 1}. Prueba a reordenar las ecuaciones."
            )


def jacobi(A, b, x0, tolerancia, max_iteraciones=100):
    _revisar_diagonal(A)
    n = len(b)
    x = [float(v) for v in x0]
    historial = [(0, x, None)]
    for k in range(1, max_iteraciones + 1):
        x_nuevo = [0.0] * n
        for i in range(n):
            suma = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_nuevo[i] = float((b[i] - suma) / A[i][i])
        error = float(error_maximo(x_nuevo, x))
        if not all(math.isfinite(v) for v in x_nuevo):
            error = math.inf
        historial.append((k, x_nuevo, error))
        if error < tolerancia or not math.isfinite(error):
            break
        x = x_nuevo
    return historial


def gauss_seidel(A, b, x0, tolerancia, max_iteraciones=100, w=1):
    if w <= 0 or w >= 2:
        raise ValueError(f"w debe estar entre 0 y 2, sin incluirlos: {w}")
    _revisar_diagonal(A)
    n = len(b)
    x = [float(v) for v in x0]
    historial = [(0, x, None)]
    for k in range(1, max_iteraciones + 1):
        x_nuevo = list(x)
        for i in range(n):
            suma = sum(A[i][j] * x_nuevo[j] for j in range(n) if j != i)
            x_gs = (b[i] - suma) / A[i][i]
            x_nuevo[i] = float((1 - w) * x[i] + w * x_gs)
        error = float(error_maximo(x_nuevo, x))
        if not all(math.isfinite(v) for v in x_nuevo):
            error = math.inf
        historial.append((k, x_nuevo, error))
        if error < tolerancia or not math.isfinite(error):
            break
        x = x_nuevo
    return historial
