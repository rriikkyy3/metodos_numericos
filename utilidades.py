def error_maximo(x_nuevo, x_viejo):
    """Criterio de parada: maximo de |x_nuevo[i] - x_viejo[i]|."""
    mayor = 0.0
    for nuevo, viejo in zip(x_nuevo, x_viejo):
        diferencia = abs(nuevo - viejo)
        if diferencia > mayor:
            mayor = diferencia
    return mayor


def es_diagonal_dominante(A):
    """True si en cada fila |a_ii| > suma de |a_ij| con j != i."""
    n = len(A)
    for i in range(n):
        diagonal = abs(A[i][i])
        suma = 0.0
        for j in range(n):
            if j != i:
                suma += abs(A[i][j])
        if diagonal <= suma:
            return False
    return True
