def factorizar_lu(A, variante="doolittle"):
    if variante not in ("doolittle", "crout"):
        raise ValueError(f"Variante desconocida: {variante}")
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]
    for k in range(n):
        if variante == "doolittle":
            L[k][k] = 1.0
            for j in range(k, n):
                suma = sum(L[k][s] * U[s][j] for s in range(k))
                U[k][j] = float(A[k][j]) - suma
            if U[k][k] == 0:
                raise ValueError(f"Pivote cero en la fila {k + 1}.")
            for i in range(k + 1, n):
                suma = sum(L[i][s] * U[s][k] for s in range(k))
                L[i][k] = (float(A[i][k]) - suma) / U[k][k]
        else:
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


def sustitucion_adelante(L, b):
    n = len(b)
    d = [0.0] * n
    for i in range(n):
        suma = sum(L[i][j] * d[j] for j in range(i))
        d[i] = float((b[i] - suma) / L[i][i])
    return d


def sustitucion_atras(U, d):
    n = len(d)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        suma = sum(U[i][j] * x[j] for j in range(i + 1, n))
        x[i] = float((d[i] - suma) / U[i][i])
    return x


def resolver_lu(A, b, variante="doolittle"):
    L, U = factorizar_lu(A, variante)
    d = sustitucion_adelante(L, b)
    return sustitucion_atras(U, d)
