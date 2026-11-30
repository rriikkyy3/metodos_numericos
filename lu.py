def _copiar(M):
    return [list(fila) for fila in M]


def _doolittle(A, pasos=None):
    n = len(A)
    U = [[float(v) for v in fila] for fila in A]
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        L[i][i] = 1.0
    for p in range(n):
        if U[p][p] == 0:
            raise ValueError(f"Pivote cero en la fila {p + 1}.")
        for q in range(p + 1, n):
            lam = -U[q][p] / U[p][p]
            if lam == 0:
                lam = 0.0
            for j in range(p + 1, n):
                U[q][j] += lam * U[p][j]
            U[q][p] = 0.0
            L[q][p] = -lam
            if pasos is not None:
                pasos.append(
                    {"fila": q, "pivote": p, "lam": lam, "U": _copiar(U), "L": _copiar(L)}
                )
    return L, U


def _crout(A):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]
    for k in range(n):
        U[k][k] = 1.0
        for i in range(k, n):
            suma = sum(L[i][s] * U[s][k] for s in range(k))
            L[i][k] = float(A[i][k]) - suma
        if L[k][k] == 0:
            raise ValueError(f"Pivote cero en la fila {k + 1}.")
        for j in range(k + 1, n):
            suma = sum(L[k][s] * U[s][j] for s in range(k))
            U[k][j] = (float(A[k][j]) - suma) / L[k][k]
    return L, U


def factorizar_lu(A, variante="doolittle", pasos=None):
    if variante == "doolittle":
        return _doolittle(A, pasos)
    if variante == "crout":
        return _crout(A)
    raise ValueError(f"Variante desconocida: {variante}")


def sustitucion_adelante(L, b):
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        suma = sum(L[i][j] * y[j] for j in range(i))
        y[i] = float((b[i] - suma) / L[i][i])
    return y


def sustitucion_atras(U, y):
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        suma = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = float((y[i] - suma) / U[i][i])
    return x


def resolver_lu(A, b, variante="doolittle"):
    L, U = factorizar_lu(A, variante)
    y = sustitucion_adelante(L, b)
    return sustitucion_atras(U, y)
