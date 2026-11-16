import math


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


def convertir_fila(texto, n):
    partes = texto.replace(",", ".").split()
    if len(partes) != n:
        raise ValueError(f"Se esperaban {n} valores y llegaron {len(partes)}.")
    fila = []
    for parte in partes:
        valor = float(parte)
        if not math.isfinite(valor):
            raise ValueError(f"'{parte}' no es un número finito.")
        fila.append(valor)
    return fila


def leer_vector(n, mensaje="Valores: "):
    while True:
        try:
            return convertir_fila(input(mensaje), n)
        except ValueError:
            print(f"Entrada inválida. Escribe {n} números separados por espacios.")


def leer_matriz(n):
    matriz = []
    for i in range(n):
        fila = leer_vector(n, f"Fila {i + 1}: ")
        matriz.append(fila)
    return matriz

def imprimir_tabla(historial, decimales=6):
    n = len(historial[0][1])
    ancho = decimales + 8
    linea = "k".rjust(4)
    for i in range(n):
        linea += ("x" + str(i + 1)).rjust(ancho)
    linea += "error".rjust(ancho)
    print(linea)
    for k, x, error in historial:
        linea = str(k).rjust(4)
        for valor in x:
            linea += f"{valor:.{decimales}f}".rjust(ancho)
        if error is None:
            linea += "-".rjust(ancho)
        else:
            linea += f"{error:.{decimales}f}".rjust(ancho)
        print(linea)


def leer_numero(mensaje, por_defecto=None):
    while True:
        texto = input(mensaje)
        if texto.strip() == "" and por_defecto is not None:
            return float(por_defecto)
        try:
            return convertir_fila(texto, 1)[0]
        except ValueError:
            print("Entrada inválida. Escribe un número.")


def leer_entero(mensaje, minimo=1, por_defecto=None):
    while True:
        texto = input(mensaje)
        if texto.strip() == "" and por_defecto is not None:
            return int(por_defecto)
        try:
            valor = int(texto)
            if valor >= minimo:
                return valor
        except ValueError:
            pass
        print(f"Entrada inválida. Escribe un entero mayor o igual que {minimo}.")


def imprimir_matriz(M, decimales=6):
    ancho = decimales + 8
    for fila in M:
        linea = ""
        for valor in fila:
            linea += f"{valor:.{decimales}f}".rjust(ancho)
        print(linea)
