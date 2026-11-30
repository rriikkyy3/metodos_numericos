from iterativos import gauss_seidel, jacobi
from lu import factorizar_lu, sustitucion_adelante, sustitucion_atras
from ejemplos import EJEMPLOS
from newton2x2 import SISTEMAS, newton_2x2
from presentacion import mostrar_ejemplo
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
    n = leer_entero("Tamaño del sistema (n, de 1 a 10): ", 1, None, 10)
    print(f"Matriz A: {n} filas. Cada fila son {n} números en una línea,")
    print("separados por espacios, con coma o punto decimal.")
    A = leer_matriz(n)
    b = leer_vector(n, "Vector b: ")
    return n, A, b


def leer_parada():
    tolerancia = leer_numero("Tolerancia (Enter = 1e-6): ", 1e-6)
    while tolerancia <= 0:
        print("La tolerancia debe ser mayor que cero.")
        tolerancia = leer_numero("Tolerancia (Enter = 1e-6): ", 1e-6)
    max_iteraciones = leer_entero("Máximo de iteraciones (1 a 1000, Enter = 100): ", 1, 100, 1000)
    return tolerancia, max_iteraciones


def avisar_dominancia(A):
    if not es_diagonal_dominante(A):
        print("Aviso: la matriz no es diagonal dominante; el método puede no converger.")
        print("Si no converge, prueba a reordenar las ecuaciones.")


def mostrar_iteraciones(historial, tolerancia):
    imprimir_tabla(historial)
    k, x, error = historial[-1]
    if error is not None and error < tolerancia:
        print(f"Convergió en {k} iteraciones: el último error, {error:.2e}, es menor que {tolerancia:g}.")
    elif error is None:
        print("No convergió: no se hizo ninguna iteración.")
    else:
        print(f"No convergió en {k} iteraciones: el último error es {error:.2e}.")


def opcion_lu():
    variante = leer_entero("Variante (1 = Doolittle, 2 = Crout): ", 1, None, 2)
    n, A, b = leer_sistema()
    if variante == 1:
        L, U = factorizar_lu(A, "doolittle")
    else:
        L, U = factorizar_lu(A, "crout")
    y = sustitucion_adelante(L, b)
    x = sustitucion_atras(U, y)
    print("L:")
    imprimir_matriz(L)
    print("U:")
    imprimir_matriz(U)
    print("y (solución de L y = b):")
    imprimir_matriz([y])
    print("x (solución de U x = y):")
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
    cantidad = len(SISTEMAS)
    print("Sistemas disponibles:")
    for i in range(cantidad):
        print(f"  {i + 1}. {SISTEMAS[i][0]}")
    numero = leer_entero(f"Sistema (1 a {cantidad}, Enter = 1): ", 1, 1, cantidad)
    descripcion, F, J, x0_sugerido = SISTEMAS[numero - 1]
    if x0_sugerido is None:
        mensaje = "Punto inicial (x y): "
    else:
        mensaje = "Punto inicial (x y, Enter = el de la diapositiva): "
    x0 = leer_vector(2, mensaje, x0_sugerido)
    tolerancia, max_iteraciones = leer_parada()
    historial = newton_2x2(F, J, x0, tolerancia, max_iteraciones)
    mostrar_iteraciones(historial, tolerancia)


def menu_resolver():
    while True:
        print()
        print("Resolver un sistema propio")
        print("1. Factorización LU")
        print("2. Jacobi")
        print("3. Gauss-Seidel / SOR")
        print("4. Newton-Raphson 2x2")
        print("0. Volver")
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
        except (ValueError, ArithmeticError) as error:
            print(f"Error: {error}")


METODOS = [
    ("lu", "Factorización LU"),
    ("jacobi", "Jacobi"),
    ("gauss_seidel", "Gauss-Seidel"),
    ("sor", "SOR"),
    ("newton", "Newton-Raphson 2x2"),
]


def recorrer_ejemplos(metodo):
    lista = EJEMPLOS[metodo]
    total = len(lista)
    for i in range(total):
        mostrar_ejemplo(metodo, lista[i], i + 1, total)
        print()
        if i + 1 < total:
            respuesta = input("Enter para el siguiente, 0 para volver: ")
        else:
            respuesta = input("No hay más en este método. Enter para volver: ")
        if respuesta.strip() == "0":
            break


def menu_ejemplos():
    while True:
        print()
        print("Casos de clase, por método")
        for i in range(len(METODOS)):
            clave, nombre = METODOS[i]
            print(f"{i + 1}. {nombre} ({len(EJEMPLOS[clave])})")
        print("0. Volver")
        opcion = input("Método: ").strip()
        if opcion == "0":
            break
        if opcion in ("1", "2", "3", "4", "5"):
            recorrer_ejemplos(METODOS[int(opcion) - 1][0])
        else:
            print("Opción no válida.")


def menu_principal():
    while True:
        print()
        print("Métodos numéricos")
        print("1. Ver los casos de clase resueltos")
        print("2. Resolver un sistema propio")
        print("0. Salir")
        opcion = input("Opción: ").strip()
        if opcion == "0":
            break
        if opcion == "1":
            menu_ejemplos()
        elif opcion == "2":
            menu_resolver()
        else:
            print("Opción no válida.")


def main():
    try:
        menu_principal()
    except (KeyboardInterrupt, EOFError):
        print()
        print("Programa terminado.")


if __name__ == "__main__":
    main()
