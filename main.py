from iterativos import gauss_seidel, jacobi
from lu import factorizar_lu, sustitucion_adelante, sustitucion_atras
from newton2x2 import f_cuaderno, jacobiano_cuaderno, newton_2x2
from utilidades import (
    es_diagonal_dominante,
    imprimir_matriz,
    imprimir_tabla,
    leer_entero,
    leer_matriz,
    leer_numero,
    leer_vector,
)


def leer_sistema():
    n = leer_entero("Tamaño del sistema (n): ")
    print(f"Matriz A: {n} filas. Cada fila son {n} números en una línea,")
    print("separados por espacios, con coma o punto decimal.")
    A = leer_matriz(n)
    b = leer_vector(n, "Vector b: ")
    return n, A, b


def leer_parada():
    tolerancia = leer_numero("Tolerancia (Enter = 1e-6): ", 1e-6)
    max_iteraciones = leer_entero("Máximo de iteraciones (Enter = 100): ", 1, 100)
    return tolerancia, max_iteraciones


def avisar_dominancia(A):
    if not es_diagonal_dominante(A):
        print("Aviso: la matriz no es diagonal dominante; el método puede no converger.")


def mostrar_iteraciones(historial, tolerancia):
    imprimir_tabla(historial)
    k, x, error = historial[-1]
    if error is not None and error < tolerancia:
        print(f"Convergió en {k} iteraciones.")
    else:
        print(f"No convergió en {k} iteraciones.")


def opcion_lu():
    variante = leer_entero("Variante (1 = Doolittle, 2 = Crout): ")
    while variante > 2:
        variante = leer_entero("Escribe 1 o 2: ")
    n, A, b = leer_sistema()
    if variante == 1:
        L, U = factorizar_lu(A, "doolittle")
    else:
        L, U = factorizar_lu(A, "crout")
    d = sustitucion_adelante(L, b)
    x = sustitucion_atras(U, d)
    print("L:")
    imprimir_matriz(L)
    print("U:")
    imprimir_matriz(U)
    print("d (solución de L d = b):")
    imprimir_matriz([d])
    print("x (solución de U x = d):")
    imprimir_matriz([x])


def opcion_jacobi():
    n, A, b = leer_sistema()
    x0 = leer_vector(n, "Vector inicial x0 (Enter = ceros): ", [0.0] * n)
    tolerancia, max_iteraciones = leer_parada()
    avisar_dominancia(A)
    historial = jacobi(A, b, x0, tolerancia, max_iteraciones)
    mostrar_iteraciones(historial, tolerancia)


def opcion_gauss_seidel():
    n, A, b = leer_sistema()
    x0 = leer_vector(n, "Vector inicial x0 (Enter = ceros): ", [0.0] * n)
    tolerancia, max_iteraciones = leer_parada()
    w = leer_numero("w de SOR (Enter = 1, Gauss-Seidel): ", 1)
    avisar_dominancia(A)
    historial = gauss_seidel(A, b, x0, tolerancia, max_iteraciones, w)
    mostrar_iteraciones(historial, tolerancia)


def opcion_newton():
    print("Sistema: x^2 + xy - 10 = 0 ; y + 3xy^2 - 57 = 0")
    x0 = leer_vector(2, "Punto inicial (x y): ")
    tolerancia, max_iteraciones = leer_parada()
    historial = newton_2x2(f_cuaderno, jacobiano_cuaderno, x0, tolerancia, max_iteraciones)
    mostrar_iteraciones(historial, tolerancia)


def main():
    while True:
        print()
        print("Métodos numéricos")
        print("1. Factorización LU")
        print("2. Jacobi")
        print("3. Gauss-Seidel / SOR")
        print("4. Newton-Raphson 2x2")
        print("0. Salir")
        opcion = input("Opción: ").strip()
        if opcion == "0":
            break
        try:
            if opcion == "1":
                opcion_lu()
            elif opcion == "2":
                opcion_jacobi()
            elif opcion == "3":
                opcion_gauss_seidel()
            elif opcion == "4":
                opcion_newton()
            else:
                print("Opción no válida.")
        except ValueError as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
