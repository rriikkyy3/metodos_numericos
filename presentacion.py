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


def _punto(x):
    return "(" + ", ".join(f"{v:g}" for v in x) + ")"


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
    L, U = factorizar_lu(A)
    print("L:")
    imprimir_matriz(L)
    print("U:")
    imprimir_matriz(U)
    if b is not None:
        y = sustitucion_adelante(L, b)
        x = sustitucion_atras(U, y)
        print("y (solución de L y = b):")
        imprimir_matriz([y])
        print("x (solución de U x = y):")
        imprimir_matriz([x])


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
