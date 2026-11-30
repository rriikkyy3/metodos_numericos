from ejemplos import reordenar
from iterativos import gauss_seidel, jacobi
from lu import factorizar_lu, resolver_lu, sustitucion_adelante, sustitucion_atras
from newton2x2 import SISTEMAS, newton_2x2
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


def _imprimir_corchetes(M):
    textos = [[_g(v) for v in fila] for fila in M]
    columnas = len(textos[0])
    anchos = [max(len(fila[j]) for fila in textos) for j in range(columnas)]
    for fila in textos:
        celdas = [fila[j].rjust(anchos[j]) for j in range(columnas)]
        print("    [ " + "  ".join(celdas) + " ]")


def _desarrollar_adelante(L, b, y):
    for i in range(len(b)):
        expresion = _g(b[i])
        for j in range(i):
            if L[i][j] != 0:
                expresion += f" - ({_g(L[i][j])})({_g(y[j])})"
        if L[i][i] != 1:
            expresion = f"({expresion}) / ({_g(L[i][i])})"
        if expresion == _g(y[i]):
            print(f"  y{i + 1} = {_g(y[i])}")
        else:
            print(f"  y{i + 1} = {expresion} = {_g(y[i])}")


def _desarrollar_atras(U, y, x):
    n = len(y)
    for i in range(n - 1, -1, -1):
        expresion = _g(y[i])
        for j in range(i + 1, n):
            if U[i][j] != 0:
                expresion += f" - ({_g(U[i][j])})({_g(x[j])})"
        print(f"  x{i + 1} = ({expresion}) / ({_g(U[i][i])}) = {_g(x[i])}")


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
        print(f"  Paso {i + 1}: f{q} += {_g(lam)} f{p}, y L{q}{p} = {_g(-lam)}")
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
    _mostrar_tabla(historial, tolerancia)
    print("Solución exacta por LU, para comparar:")
    imprimir_matriz([resolver_lu(A, b)])


def _mostrar_newton(ejemplo):
    descripcion, F, J, x0_sugerido = SISTEMAS[ejemplo["sistema"]]
    x0 = ejemplo["x0"]
    tolerancia = ejemplo["tolerancia"]
    print(f"Newton-Raphson desde x0 = {_punto(x0)}, con tolerancia {tolerancia:g}.")
    historial = newton_2x2(F, J, x0, tolerancia)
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
