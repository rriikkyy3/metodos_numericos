import builtins

import pytest

from ejemplos import EJEMPLOS
from main import main, menu_ejemplos, menu_resolver


def _simular_input(monkeypatch, respuestas):
    """Reemplaza input() por una lista de respuestas; devuelve la lista de llamadas."""
    pendientes = list(respuestas)
    llamadas = []

    def input_falso(*args):
        if not pendientes:
            raise AssertionError(
                f"input() se llamo mas de {len(respuestas)} veces (respuestas previstas: {respuestas})"
            )
        llamadas.append(args)
        return pendientes.pop(0)

    monkeypatch.setattr(builtins, "input", input_falso)
    return llamadas


def _empieza_por(salida, tokens):
    """True si alguna linea de la salida empieza por esos tokens."""
    return any(linea.split()[: len(tokens)] == tokens for linea in salida.splitlines())


def _ejecutar(monkeypatch, capsys, respuestas, menu=menu_resolver):
    """Corre ese menu con esas respuestas; devuelve la salida y el numero de llamadas."""
    llamadas = _simular_input(monkeypatch, respuestas)
    assert menu() is None
    return capsys.readouterr().out, len(llamadas)


# Sistema 3x3 de Chapra y Canale (docs/casos-de-prueba.md) con coma decimal.
FILAS_A = ["3 -0,1 -0,2", "0,1 7 -0,3", "0,3 -0,2 10"]
B = "7,85 -19,3 71,4"
X_CHAPRA = ["3.000000", "-2.500000", "7.000000"]

LU_DOOLITTLE = ["1", "1", "3", *FILAS_A, B]
# Opción 4: sistema (Enter = 1, el del cuaderno), x0, tolerancia e iteraciones.
NEWTON_POR_DEFECTO = ["4", "", "1,5 3,5", "", ""]


# Menú de resolver: opciones 1 a 4 y 0 para volver.
def test_resolver_lu_doolittle_chapra(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, [*LU_DOOLITTLE, "0"])
    assert llamadas == 8
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())
    # f32 de L.
    assert "-0.027130" in salida.split()


def test_resolver_lu_crout_chapra(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "2", "3", *FILAS_A, B, "0"])
    assert llamadas == 8
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())
    # u23 de U.
    assert "-0.041885" in salida.split()


def test_resolver_jacobi_chapra_por_defecto(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "", "", "0"]
    )
    assert llamadas == 10
    assert _empieza_por(salida, ["7", *X_CHAPRA])
    assert "Convergió" in salida
    assert "No convergió" not in salida
    assert "diagonal dominante" not in salida


def test_resolver_gauss_seidel_chapra_por_defecto(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["3", "3", *FILAS_A, B, "0 0 0", "", "", "", "0"]
    )
    assert llamadas == 11
    assert _empieza_por(salida, ["5", *X_CHAPRA])
    assert "Convergió" in salida


def test_resolver_sor_w_1_2_chapra(monkeypatch, capsys):
    # Fila k = 12 confirmada con un script de Ricardo.
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["3", "3", *FILAS_A, B, "0 0 0", "", "", "1,2", "0"]
    )
    assert llamadas == 11
    assert _empieza_por(salida, ["12", *X_CHAPRA])


def test_resolver_newton_cuaderno_por_defecto(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, [*NEWTON_POR_DEFECTO, "0"])
    assert llamadas == 6
    assert _empieza_por(salida, ["4", "2.000000", "3.000000"])
    assert "Convergió" in salida


def test_resolver_jacobi_no_converge(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "", "2", "0"]
    )
    assert llamadas == 10
    assert "No convergió" in salida


def test_resolver_jacobi_no_dominante_avisa(monkeypatch, capsys):
    # Chapra con las filas 1 y 2 intercambiadas.
    respuestas = [
        "2", "3", "0,1 7 -0,3", "3 -0,1 -0,2", "0,3 -0,2 10", "-19,3 7,85 71,4",
        "0 0 0", "", "3", "0",
    ]
    salida, llamadas = _ejecutar(monkeypatch, capsys, respuestas)
    assert llamadas == 10
    assert "diagonal dominante" in salida


def test_resolver_lu_pivote_cero_muestra_error(monkeypatch, capsys):
    # b se lee antes de factorizar.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "1", "2", "0 1", "1 1", "1 1", "0"])
    assert llamadas == 7
    assert "Error:" in salida


def test_resolver_sor_w_2_muestra_error(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["3", "3", *FILAS_A, B, "0 0 0", "", "", "2", "0"]
    )
    assert llamadas == 11
    assert "Error:" in salida


def test_resolver_newton_jacobiano_singular_muestra_error(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "", "0 0", "", "", "0"])
    assert llamadas == 6
    assert "Error:" in salida


def test_resolver_opcion_invalida(monkeypatch, capsys):
    _, llamadas = _ejecutar(monkeypatch, capsys, ["9", "x", "0"])
    assert llamadas == 3


def test_resolver_dos_opciones_seguidas(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, [*LU_DOOLITTLE, *NEWTON_POR_DEFECTO, "0"]
    )
    assert llamadas == 13
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())
    assert _empieza_por(salida, ["4", "2.000000", "3.000000"])


def test_resolver_jacobi_x0_por_defecto(monkeypatch, capsys):
    # "" en x0: vector de ceros por defecto.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["2", "3", *FILAS_A, B, "", "", "", "0"])
    assert llamadas == 10
    assert _empieza_por(salida, ["7", *X_CHAPRA])
    assert "Convergió" in salida


# Newton: los seis sistemas de newton2x2.SISTEMAS. El 1 es el del cuaderno y
# los 2 a 6 son los ejercicios 1 a 5 de NEWTON-RAPHSON_2X2.pdf, diapositivas
# 10 y 11. Filas finales calculadas con newton_2x2 por Ricardo.
def test_resolver_newton_sistema_6_sin_x0_por_defecto(monkeypatch, capsys):
    # El sistema 6 no tiene x0 en la diapositiva: la linea vacia se rechaza y
    # se vuelve a pedir.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "6", "", "1 3", "", "", "0"])
    assert llamadas == 7
    assert _empieza_por(salida, ["4", "1.150519", "3.411203"])


def test_resolver_newton_sistema_1_enter_en_todo(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "", "", "", "", "0"])
    assert llamadas == 6
    assert _empieza_por(salida, ["4", "2.000000", "3.000000"])
    assert "Convergió" in salida


def test_resolver_newton_sistema_4_enter_en_todo(monkeypatch, capsys):
    # Sistema 4 = ejercicio 3, desde (1, 1).
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "4", "", "", "", "0"])
    assert llamadas == 6
    assert _empieza_por(salida, ["5", "1.004169", "1.729637"])


def test_resolver_newton_sistema_invalido_se_vuelve_a_pedir(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "9", "1", "", "", "", "0"])
    assert llamadas == 7
    assert _empieza_por(salida, ["4", "2.000000", "3.000000"])


def test_resolver_newton_sistema_5_cero_sin_signo(monkeypatch, capsys):
    # Sistema 5 = ejercicio 4, desde (pi/9, pi/6): converge a (0, pi/4) y el x
    # de k = 5 sale negativo por redondeo. Se imprime sin signo.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "5", "", "", "", "0"])
    assert llamadas == 6
    assert _empieza_por(salida, ["5", "0.000000", "0.785398"])


def test_resolver_newton_desbordamiento_muestra_error(monkeypatch, capsys):
    # Sistema 4 = ejercicio 3 (e^x): math.exp(800) lanza OverflowError en la
    # primera evaluacion. El menú captura ValueError y ArithmeticError.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "4", "800 0", "", "", "0"])
    assert llamadas == 6
    assert "Error:" in salida


# Menú de ejemplos: 1 = LU, 2 = Jacobi, 3 = Gauss-Seidel, 4 = SOR, 5 = Newton
# y 0 para volver. Muestra los ejemplos de ejemplos.EJEMPLOS en orden y, tras
# cada uno, hace una llamada a input(): Enter sigue y "0" vuelve al menú de
# métodos.
def test_menu_ejemplos_lu_completo_con_enter(monkeypatch, capsys):
    # 1 llamada del menú, 6 tras los ejemplos y el "0" de volver.
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["1", "", "", "", "", "", "", "0"], menu_ejemplos
    )
    assert llamadas == 8
    posiciones = [salida.find(f"Ejemplo {i} de 6") for i in range(1, 7)]
    assert -1 not in posiciones
    assert posiciones == sorted(posiciones)


def test_menu_ejemplos_cero_corta_tras_el_primero(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "0", "0"], menu_ejemplos)
    assert llamadas == 3
    assert "Ejemplo 1 de 6" in salida
    assert "Ejemplo 2 de 6" not in salida


def test_menu_ejemplos_opcion_invalida(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["9", "x", "0"], menu_ejemplos)
    assert llamadas == 3
    assert "Ejemplo" not in salida


def test_menu_ejemplos_cada_opcion_es_su_metodo(monkeypatch, capsys):
    metodos = ["lu", "jacobi", "gauss_seidel", "sor", "newton"]
    for opcion, metodo in enumerate(metodos, start=1):
        ejemplos = EJEMPLOS[metodo]
        respuestas = [str(opcion), *[""] * len(ejemplos), "0"]
        salida, llamadas = _ejecutar(monkeypatch, capsys, respuestas, menu_ejemplos)
        assert llamadas == len(ejemplos) + 2, metodo
        origenes = [
            linea.strip() for linea in salida.splitlines() if linea.strip().startswith("Origen:")
        ]
        assert origenes == [f"Origen: {ejemplo['origen']}" for ejemplo in ejemplos], metodo


# Menú principal: 1 = ejemplos, 2 = resolver y 0 para salir.
def test_main_ejemplos_jacobi_completo(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "2", "", "", "", "0", "0"], main)
    assert llamadas == 7
    assert "Ejemplo 3 de 3" in salida


def test_main_resolver_entra_y_sale(monkeypatch, capsys):
    _, llamadas = _ejecutar(monkeypatch, capsys, ["2", "0", "0"], main)
    assert llamadas == 3


def test_main_resolver_lu_chapra(monkeypatch, capsys):
    # La opción 2 es el menú de resolver: LU de Chapra desde el menú principal.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["2", *LU_DOOLITTLE, "0", "0"], main)
    assert llamadas == 10
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())


def test_main_principal_opcion_invalida(monkeypatch, capsys):
    _, llamadas = _ejecutar(monkeypatch, capsys, ["9", "x", "0"], main)
    assert llamadas == 3


# Ctrl+C: main() captura KeyboardInterrupt, imprime "Programa terminado" y
# retorna None.
def test_main_ctrl_c_termina_con_programa_terminado(monkeypatch, capsys):
    # En el menú principal, en el de ejemplos, en el de resolver, dentro de
    # leer_entero, a mitad de la matriz y tras un ejemplo.
    for respuestas in [[], ["1"], ["2"], ["2", "1"], ["2", "2", "3"], ["1", "2"]]:
        pendientes = list(respuestas)

        def input_falso(*args):
            if not pendientes:
                raise KeyboardInterrupt
            return pendientes.pop(0)

        monkeypatch.setattr(builtins, "input", input_falso)
        capsys.readouterr()
        # pytest corta toda la sesión si un test deja escapar KeyboardInterrupt.
        try:
            resultado = main()
        except KeyboardInterrupt:
            pytest.fail(f"main() dejo escapar KeyboardInterrupt con {respuestas}")
        assert resultado is None, respuestas
        assert "Programa terminado" in capsys.readouterr().out, respuestas


# Rangos de leer_entero en el menú: n de 1 a 10, máximo de iteraciones de 1 a
# 1000 y sistema de Newton de 1 a 6. Fuera de rango se vuelve a pedir.
def test_resolver_n_mayor_que_10_se_vuelve_a_pedir(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "1", "11", "3", *FILAS_A, B, "0"])
    assert llamadas == 9
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())


def test_resolver_n_10_se_acepta(monkeypatch, capsys):
    # 2 x_i = 2 i, con i de 1 a 10: x = (1, 2, ..., 10).
    filas = [" ".join("2" if j == i else "0" for j in range(10)) for i in range(10)]
    b = " ".join(str(2 * i) for i in range(1, 11))
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "1", "10", *filas, b, "0"])
    assert llamadas == 15
    x = [f"{i}.000000" for i in range(1, 11)]
    assert any(linea.split() == x for linea in salida.splitlines())


def test_resolver_maximo_de_iteraciones_mayor_que_1000_se_vuelve_a_pedir(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "", "1001", "1000", "0"]
    )
    assert llamadas == 11
    assert _empieza_por(salida, ["7", *X_CHAPRA])
    assert "Convergió" in salida
    # Si "1001" se aceptara, "1000" se leería como opción del menú.
    assert "Opción no válida" not in salida


def test_resolver_newton_sistema_7_se_vuelve_a_pedir(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "7", "6", "1 3", "", "", "0"])
    assert llamadas == 7
    assert _empieza_por(salida, ["4", "1.150519", "3.411203"])


# Tolerancia: debe ser mayor que 0. Con 0 o negativa se avisa y se vuelve a
# pedir.
def test_resolver_tolerancia_no_positiva_se_vuelve_a_pedir(monkeypatch, capsys):
    # (respuestas, llamadas, fila de parada): las de los tests por defecto,
    # con "0" y "-1" antes del Enter de la tolerancia.
    rechazadas = ["0", "-1"]
    casos = [
        (["2", "3", *FILAS_A, B, "0 0 0", *rechazadas, "", "", "0"], 12, ["7", *X_CHAPRA]),
        (["3", "3", *FILAS_A, B, "0 0 0", *rechazadas, "", "", "", "0"], 13, ["5", *X_CHAPRA]),
        (["4", "", "", *rechazadas, "", "", "0"], 8, ["4", "2.000000", "3.000000"]),
    ]
    for respuestas, llamadas_esperadas, fila in casos:
        salida, llamadas = _ejecutar(monkeypatch, capsys, respuestas)
        assert llamadas == llamadas_esperadas, respuestas
        assert _empieza_por(salida, fila), respuestas
        assert "Convergió" in salida, respuestas
        assert "No convergió" not in salida, respuestas
        assert "Opción no válida" not in salida, respuestas


def test_resolver_tolerancia_no_positiva_avisa(monkeypatch, capsys):
    # input() está simulado y no imprime: las líneas de más son los avisos.
    sin_rechazo, _ = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "", "", "0"]
    )
    con_rechazo, _ = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "0", "-1", "", "", "0"]
    )
    assert "Convergió" in con_rechazo
    assert len(con_rechazo.splitlines()) > len(sin_rechazo.splitlines())


def test_resolver_tolerancia_positiva_pequena_se_acepta(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "1e-12", "", "0"]
    )
    assert llamadas == 10
    assert "Convergió" in salida
    assert "No convergió" not in salida
