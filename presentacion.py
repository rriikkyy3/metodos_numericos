import math

from ejemplos import reordenar
from iterativos import gauss_seidel, jacobi
from lu import factorizar_lu, resolver_lu, sustitucion_adelante, sustitucion_atras
from newton2x2 import SISTEMAS, inversa_2x2, newton_2x2
from utilidades import es_diagonal_dominante, imprimir_matriz, imprimir_tabla

SEPARADOR = "-" * 64


def _aumentada(A, b):
    filas = []
    for i in range(len(A)):
        filas.append(list(A[i]) + [b[i]])
    return filas


def _g(valor):
    texto = f"{valor:g}"
    if texto == "-0":
        texto = "0"
    return texto


def _punto(x):
    return "(" + ", ".join(_g(v) for v in x) + ")"


def _n(valor, decimales=8):
    if valor == 0:
        return "0"
    if not math.isfinite(valor) or abs(valor) < 10 ** (2 - decimales):
        return f"{valor:.3g}"
    texto = f"{valor:.{decimales}f}".rstrip("0").rstrip(".")
    if texto == "-0":
        texto = "0"
    return texto


def _decimales(tolerancia):
    return max(8, math.ceil(-math.log10(tolerancia) - 1e-9) + 2)


def _punto_n(x, decimales=8):
    return "(" + ", ".join(_n(v, decimales) for v in x) + ")"


def _imprimir_corchetes(M, decimales=8):
    textos = [[_n(v, decimales) for v in fila] for fila in M]
    columnas = len(textos[0])
    anchos = [max(len(fila[j]) for fila in textos) for j in range(columnas)]
    for fila in textos:
        celdas = [fila[j].rjust(anchos[j]) for j in range(columnas)]
        print("    [ " + "  ".join(celdas) + " ]")


def _desarrollar_adelante(L, b, y):
    for i in range(len(b)):
        expresion = _n(b[i])
        for j in range(i):
            if L[i][j] != 0:
                expresion += f" - ({_n(L[i][j])})({_n(y[j])})"
        if L[i][i] != 1:
            expresion = f"({expresion}) / ({_n(L[i][i])})"
        if expresion == _n(y[i]):
            print(f"  y{i + 1} = {_n(y[i])}")
        else:
            print(f"  y{i + 1} = {expresion} = {_n(y[i])}")


def _desarrollar_atras(U, y, x):
    n = len(y)
    for i in range(n - 1, -1, -1):
        expresion = _n(y[i])
        for j in range(i + 1, n):
            if U[i][j] != 0:
                expresion += f" - ({_n(U[i][j])})({_n(x[j])})"
        print(f"  x{i + 1} = ({expresion}) / ({_n(U[i][i])}) = {_n(x[i])}")


def _visibles(historial, tolerancia):
    k, x, error = historial[-1]
    if error is not None and error < tolerancia:
        return historial
    return historial[:11]


def _desarrollar_iterativo(metodo, A, b, w, historial, d):
    n = len(b)
    for k in range(1, len(historial)):
        anterior = historial[k - 1][1]
        nuevo = historial[k][1]
        print(f"  Iteración {k}:")
        for i in range(n):
            expresion = _n(b[i], d)
            for j in range(n):
                if j != i and A[i][j] != 0:
                    if metodo != "jacobi" and j < i:
                        valor = nuevo[j]
                    else:
                        valor = anterior[j]
                    expresion += f" - ({_n(A[i][j], d)})({_n(valor, d)})"
            expresion = f"({expresion}) / ({_n(A[i][i], d)})"
            if metodo == "sor":
                expresion = f"(1 - {_n(w, d)})({_n(anterior[i], d)}) + {_n(w, d)} {expresion}"
            print(f"    x{i + 1} = {expresion} = {_n(nuevo[i], d)}")
        print(f"    error = {_g(historial[k][2])}")


def _desarrollar_newton(F, J, historial, d):
    for k in range(1, len(historial)):
        anterior = historial[k - 1][1]
        nuevo = historial[k][1]
        f = F(anterior[0], anterior[1])
        jacobiano = J(anterior[0], anterior[1])
        inversa = inversa_2x2(jacobiano)
        det = jacobiano[0][0] * jacobiano[1][1] - jacobiano[0][1] * jacobiano[1][0]
        dx = inversa[0][0] * f[0] + inversa[0][1] * f[1]
        dy = inversa[1][0] * f[0] + inversa[1][1] * f[1]
        print(f"  Iteración {k}, desde X{k - 1} = {_punto_n(anterior, d)}:")
        print(f"    F(X{k - 1}) = {_punto_n(f, d)}")
        print(f"    J(X{k - 1}):")
        _imprimir_corchetes(jacobiano, d)
        print(f"    det J = {_n(det, d)}")
        print("    Inversa de J:")
        _imprimir_corchetes(inversa, d)
        print(f"    J^-1 F = {_punto_n([dx, dy], d)}")
        print(f"    X{k} = X{k - 1} - J^-1 F = {_punto_n(nuevo, d)}")
        print(f"    error = {_g(historial[k][2])}")


def _mostrar_tabla(historial, tolerancia):
    k, x, error = historial[-1]
    if error is not None and error < tolerancia:
        imprimir_tabla(historial)
        print(f"Convergió en {k} iteraciones: el último error, {error:.2e}, es menor que {tolerancia:g}.")
    else:
        imprimir_tabla(historial[:11])
        print(f"No convergió en {k} iteraciones: el último error es {error:.2e}.")
        print("Se muestran las 10 primeras.")


def _mostrar_lu(ejemplo):
    A = ejemplo["A"]
    b = ejemplo["b"]
    if b is None:
        print("Matriz A:")
        imprimir_matriz(A)
    else:
        print("Matriz aumentada [A | b]:")
        imprimir_matriz(_aumentada(A, b))
    pasos = []
    L, U = factorizar_lu(A, "doolittle", pasos)
    print("Eliminación: cada paso es f_q += lambda f_p, y se guarda L_qp = -lambda.")
    for i in range(len(pasos)):
        q = pasos[i]["fila"] + 1
        p = pasos[i]["pivote"] + 1
        lam = pasos[i]["lam"]
        print(f"  Paso {i + 1}: f{q} += {_n(lam)} f{p}, y L{q}{p} = {_n(-lam)}")
        _imprimir_corchetes(pasos[i]["U"])
    print("L:")
    imprimir_matriz(L)
    print("U:")
    imprimir_matriz(U)
    if b is not None:
        n = len(b)
        y = sustitucion_adelante(L, b)
        print("Sustitución hacia adelante, L y = b:")
        _desarrollar_adelante(L, b, y)
        print("y (solución de L y = b):")
        imprimir_matriz([y])
        x = sustitucion_atras(U, y)
        print("Sustitución hacia atrás, U x = y:")
        _desarrollar_atras(U, y, x)
        print("x (solución de U x = y):")
        imprimir_matriz([x])
        Ax = [sum(A[i][j] * x[j] for j in range(n)) for i in range(n)]
        print(f"Comprobación: A x = {_punto(Ax)}, que coincide con b = {_punto(b)}.")


def _mostrar_iterativo(metodo, ejemplo):
    A = ejemplo["A"]
    b = ejemplo["b"]
    x0 = ejemplo["x0"]
    tolerancia = ejemplo["tolerancia"]
    print("Matriz aumentada [A | b]:")
    imprimir_matriz(_aumentada(A, b))
    if ejemplo["orden"] is not None:
        A, b = reordenar(A, b, ejemplo["orden"])
        filas = ", ".join(str(i + 1) for i in ejemplo["orden"])
        print(f"Reordenada con las filas {filas}, para que sea diagonal dominante:")
        imprimir_matriz(_aumentada(A, b))
    if not es_diagonal_dominante(A):
        print("Aviso: la matriz no es diagonal dominante; el método puede no converger.")
    w = 1
    if metodo == "jacobi":
        print(f"Jacobi desde x0 = {_punto(x0)}, con tolerancia {tolerancia:g}.")
        historial = jacobi(A, b, x0, tolerancia)
    elif metodo == "gauss_seidel":
        print(f"Gauss-Seidel desde x0 = {_punto(x0)}, con tolerancia {tolerancia:g}.")
        historial = gauss_seidel(A, b, x0, tolerancia)
    else:
        w = ejemplo["w"]
        print(f"SOR con w = {w:g} desde x0 = {_punto(x0)}, con tolerancia {tolerancia:g}.")
        historial = gauss_seidel(A, b, x0, tolerancia, w=w)
    print("Desarrollo de cada iteración:")
    d = _decimales(tolerancia)
    _desarrollar_iterativo(metodo, A, b, w, _visibles(historial, tolerancia), d)
    print("Resumen:")
    _mostrar_tabla(historial, tolerancia)
    print("Solución exacta por LU, para comparar:")
    imprimir_matriz([resolver_lu(A, b)])


def _mostrar_newton(ejemplo):
    descripcion, F, J, x0_sugerido = SISTEMAS[ejemplo["sistema"]]
    x0 = ejemplo["x0"]
    tolerancia = ejemplo["tolerancia"]
    print(f"Newton-Raphson desde X0 = {_punto_n(x0)}, con tolerancia {tolerancia:g}.")
    historial = newton_2x2(F, J, x0, tolerancia)
    print("Desarrollo de cada iteración:")
    d = _decimales(tolerancia)
    _desarrollar_newton(F, J, _visibles(historial, tolerancia), d)
    print("Resumen:")
    _mostrar_tabla(historial, tolerancia)


def mostrar_ejemplo(metodo, ejemplo, numero, total):
    print()
    print(f"Ejemplo {numero} de {total}: {ejemplo['titulo']}")
    print(f"Origen: {ejemplo['origen']}")
    print(SEPARADOR)
    if ejemplo["enunciado"] != "":
        print(ejemplo["enunciado"])
    if metodo == "lu":
        _mostrar_lu(ejemplo)
    elif metodo == "newton":
        _mostrar_newton(ejemplo)
    else:
        _mostrar_iterativo(metodo, ejemplo)
    if ejemplo["nota"] != "":
        print("Nota: " + ejemplo["nota"])
