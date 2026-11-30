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


def leer_vector(n, mensaje="Valores: ", por_defecto=None):
    ejemplo = " ".join(str(i + 1) for i in range(n))
    while True:
        texto = input(mensaje)
        if texto.strip() == "" and por_defecto is not None:
            return [float(v) for v in por_defecto]
        try:
            return convertir_fila(texto, n)
        except ValueError:
            print(f"Entrada inválida. Escribe {n} números en una línea, por ejemplo: {ejemplo}")


def leer_matriz(n):
    matriz = []
    for i in range(n):
        fila = leer_vector(n, f"Fila {i + 1}: ")
        matriz.append(fila)
    return matriz

def _formatear(valor, decimales):
    if abs(valor) >= 1e6:
        return f"{valor:.{decimales}e}"
    texto = f"{valor:.{decimales}f}"
    if float(texto) == 0:
        texto = texto.lstrip("-")
    return texto


def _imprimir_filas(filas):
    columnas = len(filas[0])
    anchos = []
    for j in range(columnas):
        anchos.append(max(len(fila[j]) for fila in filas) + 2)
    for fila in filas:
        linea = ""
        for j in range(columnas):
            linea += fila[j].rjust(anchos[j])
        print(linea)


def imprimir_tabla(historial, decimales=6):
    n = len(historial[0][1])
    encabezado = ["k"]
    for i in range(n):
        encabezado.append("x" + str(i + 1))
    encabezado.append("error")
    filas = [encabezado]
    for k, x, error in historial:
        fila = [str(k)]
        for valor in x:
            fila.append(_formatear(valor, decimales))
        if error is None:
            fila.append("-")
        else:
            fila.append(_formatear(error, decimales))
        filas.append(fila)
    _imprimir_filas(filas)


def leer_numero(mensaje, por_defecto=None):
    while True:
        texto = input(mensaje)
        if texto.strip() == "" and por_defecto is not None:
            return float(por_defecto)
        try:
            return convertir_fila(texto, 1)[0]
        except ValueError:
            print("Entrada inválida. Escribe un número.")


def leer_entero(mensaje, minimo=1, por_defecto=None, maximo=None):
    while True:
        texto = input(mensaje)
        if texto.strip() == "" and por_defecto is not None:
            return int(por_defecto)
        try:
            valor = int(texto)
            if valor >= minimo and (maximo is None or valor <= maximo):
                return valor
        except ValueError:
            pass
        if maximo is None:
            print(f"Entrada inválida. Escribe un entero mayor o igual que {minimo}.")
        else:
            print(f"Entrada inválida. Escribe un entero entre {minimo} y {maximo}.")


def imprimir_matriz(M, decimales=6):
    filas = []
    for fila in M:
        filas.append([_formatear(valor, decimales) for valor in fila])
    _imprimir_filas(filas)
