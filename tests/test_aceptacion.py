import builtins
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ejemplos import EJEMPLOS, reordenar
from iterativos import gauss_seidel, jacobi
from lu import factorizar_lu, resolver_lu
from newton2x2 import SISTEMAS, newton_2x2
from presentacion import mostrar_ejemplo
from utilidades import es_diagonal_dominante


RAIZ = Path(__file__).resolve().parent.parent

METODOS = ["lu", "jacobi", "gauss_seidel", "sor", "newton"]

# Un valor a 6 decimales (utilidades.imprimir_matriz) y un valor de la tabla
# de iteraciones, como en tests/test_presentacion.py.
VALOR = re.compile(r"-?\d+\.\d{6}")
VALOR_DE_TABLA = re.compile(r"-|-?\d+\.\d{6}(e[+-]\d+)?")

# k de parada de cada ejemplo, las de tests/test_ejemplos.py. El primero de
# Gauss-Seidel (racks) no converge: hace las 100 iteraciones.
K_DE_PARADA = {
    "lu": [],
    "jacobi": [17, 18, 31],
    "gauss_seidel": [None, 9, 8, 10],
    "sor": [11, 15, 25, 7, 5, 14],
    "newton": [4, 5, 5, 5, 5, 4],
}

# Sistema 3x3 de Chapra y Canale (docs/casos-de-prueba.md) con coma decimal,
# como en tests/test_main.py.
FILAS_CHAPRA = ["3 -0,1 -0,2", "0,1 7 -0,3", "0,3 -0,2 10"]
B_CHAPRA = "7,85 -19,3 71,4"
X_CHAPRA = ["3.000000", "-2.500000", "7.000000"]


def _sesion(*respuestas):
    """Lo que se teclea, una respuesta por linea."""
    return "".join(respuesta + "\n" for respuesta in respuestas)


def _programa(entrada):
    """Corre el programa real con esa entrada: codigo 0, stderr vacio, sin Traceback.

    Devuelve las lineas de stdout. La primera linea de resultado sale pegada
    al ultimo prompt, porque la entrada no se ve en la salida.
    """
    proceso = subprocess.run(
        [sys.executable, "main.py"],
        input=entrada,
        cwd=RAIZ,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proceso.returncode == 0, (entrada, proceso.stderr)
    assert proceso.stderr == "", entrada
    assert "Traceback" not in proceso.stdout, entrada
    return [linea.strip() for linea in proceso.stdout.splitlines()]


def _casos_de_clase(metodo):
    """El menu de casos de clase de ese metodo, completo con Enter."""
    opcion = METODOS.index(metodo) + 1
    cantidad = len(EJEMPLOS[metodo])
    return _programa(_sesion("1", str(opcion), *[""] * cantidad, "0", "0"))


def _bloque_del_ejemplo(lineas, numero, total):
    """Las lineas de ese ejemplo, hasta el encabezado del siguiente."""
    inicio = None
    for i, linea in enumerate(lineas):
        if linea.startswith(f"Ejemplo {numero} de {total}:"):
            inicio = i
        elif inicio is not None and linea.startswith("Ejemplo "):
            return lineas[inicio:i]
    assert inicio is not None, f"no aparece el ejemplo {numero} de {total}"
    return lineas[inicio:]


def _filas_numericas(lineas, cantidad):
    """Las lineas que son solo esa cantidad de valores de 6 decimales."""
    filas = []
    for linea in lineas:
        tokens = linea.split()
        if len(tokens) == cantidad and all(VALOR.fullmatch(token) for token in tokens):
            filas.append(tokens)
    return filas


def _filas_de_tabla(lineas, n):
    """Las filas de la tabla de iteraciones: k entero, n valores y el error."""
    filas = []
    for linea in lineas:
        tokens = linea.split()
        if len(tokens) != n + 2 or not tokens[0].isdigit():
            continue
        if all(VALOR_DE_TABLA.fullmatch(token) for token in tokens[1:]):
            filas.append(tokens)
    return filas


def _lineas_de_parada(lineas):
    return [linea for linea in lineas if linea.startswith(("Convergió", "No convergió"))]


def _assert_misma_tabla(lineas_a_mano, lineas_de_clase, n, k_de_parada):
    """La tabla y la linea de parada tecleadas a mano son las del caso de clase."""
    tabla = _filas_de_tabla(lineas_a_mano, n)
    assert tabla == _filas_de_tabla(lineas_de_clase, n)
    assert [int(fila[0]) for fila in tabla] == list(range(k_de_parada + 1))
    parada = _lineas_de_parada(lineas_a_mano)
    assert parada == _lineas_de_parada(lineas_de_clase)
    assert len(parada) == 1
    assert parada[0].startswith(f"Convergió en {k_de_parada} iteraciones")


# BLOQUE 1. Caja negra: el programa real, con la entrada por stdin.
def test_caja_negra_casos_de_clase_cada_metodo_completo():
    for metodo in METODOS:
        ejemplos = EJEMPLOS[metodo]
        total = len(ejemplos)
        encabezados = [linea for linea in _casos_de_clase(metodo) if linea.startswith("Ejemplo ")]
        assert encabezados == [
            f"Ejemplo {i + 1} de {total}: {ejemplo['titulo']}" for i, ejemplo in enumerate(ejemplos)
        ], metodo


def test_caja_negra_casos_de_clase_convergencia():
    for metodo in METODOS:
        parada = _lineas_de_parada(_casos_de_clase(metodo))
        assert len(parada) == len(K_DE_PARADA[metodo]), metodo
        for linea, k in zip(parada, K_DE_PARADA[metodo]):
            if k is None:
                assert linea.startswith("No convergió en 100 iteraciones"), (metodo, linea)
            else:
                assert linea.startswith(f"Convergió en {k} iteraciones"), (metodo, linea)


# Coherencia: un ejemplo de clase tecleado a mano en "Resolver un sistema
# propio" da lo mismo que en "casos de clase". Las filas se teclean tal como
# estan en las diapositivas.
def test_coherencia_lu_diapositivas_8_a_10():
    # FACTORIZACION_L_U_.pdf, diapositivas 8 a 10: x = (4, 2, 1).
    a_mano = _programa(
        _sesion("2", "1", "1", "3", "2 -3 1", "-4 9 2", "6 -12 -2", "3 4 -2", "0", "0")
    )
    de_clase = _bloque_del_ejemplo(_casos_de_clase("lu"), 3, 6)
    # L (3 filas), U (3 filas), y, x.
    filas = _filas_numericas(a_mano, 3)
    assert len(filas) == 8
    assert filas == _filas_numericas(de_clase, 3)
    assert filas[-1] == ["4.000000", "2.000000", "1.000000"]


def test_coherencia_jacobi_2():
    # JACOBI.pdf, diapositiva 13: el sistema diagonal dominante, k = 18.
    a_mano = _programa(
        _sesion("2", "2", "3", "10 1 2", "4 6 -1", "-2 3 8", "3 9 51", "", "", "", "0", "0")
    )
    de_clase = _bloque_del_ejemplo(_casos_de_clase("jacobi"), 2, 3)
    _assert_misma_tabla(a_mano, de_clase, 3, 18)


def test_coherencia_gauss_seidel_4():
    # GAUS-SEIDEL.pdf, diapositiva 16: el sistema diagonal dominante, k = 10.
    a_mano = _programa(
        _sesion("2", "3", "3", "12 3 -5", "3 -8 -3", "5 4 -12", "1 1 3", "", "", "", "", "0", "0")
    )
    de_clase = _bloque_del_ejemplo(_casos_de_clase("gauss_seidel"), 4, 4)
    _assert_misma_tabla(a_mano, de_clase, 3, 10)


def test_coherencia_sor_2():
    # GAUS-SEIDEL_SOR.pdf, diapositiva 7: w = 1,25, valores iniciales (1, 1, 1)
    # y exactitud de 7 decimales, k = 15.
    a_mano = _programa(
        _sesion(
            "2", "3", "3", "4 3 0", "3 4 -1", "0 -1 4", "24 30 -24",
            "1 1 1", "0,0000001", "", "1,25", "0", "0",
        )
    )
    de_clase = _bloque_del_ejemplo(_casos_de_clase("sor"), 2, 6)
    _assert_misma_tabla(a_mano, de_clase, 3, 15)


def test_coherencia_newton_los_seis_sistemas():
    # Enter en todo salvo en el sexto, que no tiene x0 en la diapositiva y
    # parte de (1, 3).
    casos = _casos_de_clase("newton")
    for numero in range(1, 7):
        x0 = "1 3" if numero == 6 else ""
        a_mano = _programa(_sesion("2", "4", str(numero), x0, "", "", "0", "0"))
        de_clase = _bloque_del_ejemplo(casos, numero, 6)
        _assert_misma_tabla(a_mano, de_clase, 2, K_DE_PARADA["newton"][numero - 1])


def test_coma_y_punto_dan_la_misma_salida():
    # Chapra en LU, Jacobi y SOR con w = 1,2 en una misma sesion.
    con_coma = _sesion(
        "2",
        "1", "1", "3", *FILAS_CHAPRA, B_CHAPRA,
        "2", "3", *FILAS_CHAPRA, B_CHAPRA, "0 0 0", "0,000001", "",
        "3", "3", *FILAS_CHAPRA, B_CHAPRA, "0 0 0", "", "", "1,2",
        "0", "0",
    )
    assert "," in con_coma
    lineas = _programa(con_coma)
    assert lineas == _programa(con_coma.replace(",", "."))
    # La x de LU y las filas de parada de tests/test_main.py: k = 7 y k = 12.
    assert X_CHAPRA in _filas_numericas(lineas, 3)
    tabla = _filas_de_tabla(lineas, 3)
    assert ["7", *X_CHAPRA] in [fila[:4] for fila in tabla]
    assert ["12", *X_CHAPRA] in [fila[:4] for fila in tabla]


# BLOQUE 2. Oraculo independiente: numpy.linalg.solve.
def _sistema(ejemplo):
    """A y b del ejemplo, reordenados si tiene orden."""
    if ejemplo.get("orden") is None:
        return ejemplo["A"], ejemplo["b"]
    return reordenar(ejemplo["A"], ejemplo["b"], ejemplo["orden"])


def _lineales():
    """Los sistemas lineales del catalogo con b: (metodo, posicion, ejemplo)."""
    return [
        (metodo, i, ejemplo)
        for metodo in ["lu", "jacobi", "gauss_seidel", "sor"]
        for i, ejemplo in enumerate(EJEMPLOS[metodo])
        if ejemplo["b"] is not None
    ]


def _con_numpy(A, b):
    return np.linalg.solve(np.array(A, dtype=float), np.array(b, dtype=float)).tolist()


def _historial_iterativo(metodo, A, b, x0, tolerancia, w=1):
    if metodo == "jacobi":
        return jacobi(A, b, x0, tolerancia)
    return gauss_seidel(A, b, x0, tolerancia, w=w)


def test_oraculo_lu_contra_numpy():
    lineales = _lineales()
    assert len(lineales) == 18
    for metodo, i, ejemplo in lineales:
        A, b = _sistema(ejemplo)
        esperado = _con_numpy(A, b)
        for variante in ["doolittle", "crout"]:
            x = resolver_lu(A, b, variante)
            assert x == pytest.approx(esperado, abs=1e-9), (metodo, i, variante)


def test_oraculo_iterativos_contra_numpy():
    # Sin racks (el primero de Gauss-Seidel), que no converge. El cuarto y el
    # quinto de SOR paran con tolerancia 0.02 y 0.01.
    comparados = 0
    for metodo, i, ejemplo in _lineales():
        if metodo == "lu" or (metodo, i) == ("gauss_seidel", 0):
            continue
        A, b = _sistema(ejemplo)
        historial = _historial_iterativo(
            metodo, A, b, ejemplo["x0"], ejemplo["tolerancia"], ejemplo.get("w", 1)
        )
        _, x, error = historial[-1]
        assert error < ejemplo["tolerancia"], (metodo, i)
        tol = 0.05 if (metodo, i) in [("sor", 3), ("sor", 4)] else 1e-4
        assert x == pytest.approx(_con_numpy(A, b), abs=tol), (metodo, i)
        comparados += 1
    assert comparados == 12


def test_oraculo_newton_F_se_anula():
    assert len(EJEMPLOS["newton"]) == 6
    for ejemplo in EJEMPLOS["newton"]:
        _, F, J, _ = SISTEMAS[ejemplo["sistema"]]
        _, x, error = newton_2x2(F, J, ejemplo["x0"], ejemplo["tolerancia"])[-1]
        assert error < ejemplo["tolerancia"], ejemplo["titulo"]
        assert F(x[0], x[1]) == pytest.approx([0, 0], abs=1e-6), ejemplo["titulo"]


# BLOQUE 3. Cada ecuacion impresa es cierta.
INCOGNITA = re.compile(r"[xy]\d+")
SOLO_ARITMETICA = re.compile(r"[\d.e+\-*/() ]+")
# Un numero de una expresion impresa. El "-" de una resta va entre espacios y
# no entra; el de "(-2)" si.
NUMERO = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]\d+)?")
PASO = re.compile(r"Paso (\d+): f(\d+) \+= (\S+) f(\d+), y L(\d)(\d) = (\S+)")


def _mostrar(monkeypatch, capsys, metodo, posicion):
    """Llama a mostrar_ejemplo con input() prohibido; devuelve las lineas impresas."""

    def input_prohibido(*args):
        raise AssertionError("mostrar_ejemplo no debe llamar a input()")

    monkeypatch.setattr(builtins, "input", input_prohibido)
    ejemplos = EJEMPLOS[metodo]
    capsys.readouterr()
    mostrar_ejemplo(metodo, ejemplos[posicion], posicion + 1, len(ejemplos))
    return [linea.strip() for linea in capsys.readouterr().out.splitlines()]


def _evaluar(expresion):
    """El valor de una expresion impresa: ")(" y "numero (" son productos."""
    assert SOLO_ARITMETICA.fullmatch(expresion), expresion
    python = expresion.replace(")(", ") * (")
    python = re.sub(r"(\d) \(", r"\1 * (", python)
    return eval(python, {"__builtins__": {}})


def _d(tolerancia):
    """Los decimales del desarrollo en los iterativos y en Newton, como en tests/test_presentacion.py."""
    return max(8, math.ceil(-math.log10(tolerancia)) + 2)


def _cota(expresion, u):
    """Lo mas que el redondeo a d decimales separa una expresion de su valor impreso.

    Cada numero impreso dista a lo sumo u = 0.5 * 10^-d del que uso el calculo:
    se mueve u cada numero de la expresion, se suman los cambios del resultado
    y se suma u por el valor impreso.
    """
    base = _evaluar(expresion)
    cota = u
    for numero in NUMERO.finditer(expresion):
        movido = repr(float(numero.group()) + u)
        cota += abs(_evaluar(expresion[: numero.start()] + movido + expresion[numero.end() :]) - base)
    return cota


def test_cada_ecuacion_impresa_es_cierta(monkeypatch, capsys):
    # Lineas "x{i} = <expresion> = <valor>" e "y{i} = <expresion> = <valor>".
    # La tolerancia de cada linea es lo que permite el redondeo de sus numeros
    # (_cota), con un 1 % por los terminos de segundo orden. En Jacobi 1 queda
    # cerca de 1.4e-8; con "{:g}" la diferencia llegaba a 1e-6.
    ecuaciones = 0
    for metodo in METODOS:
        for i, ejemplo in enumerate(EJEMPLOS[metodo]):
            u = 0.5 * 10 ** -(8 if metodo == "lu" else _d(ejemplo["tolerancia"]))
            for linea in _mostrar(monkeypatch, capsys, metodo, i):
                partes = linea.split(" = ")
                if len(partes) != 3 or not INCOGNITA.fullmatch(partes[0]):
                    continue
                tol = 1.01 * _cota(partes[1], u)
                assert _evaluar(partes[1]) == pytest.approx(float(partes[2]), abs=tol), (
                    metodo, i, linea,
                )
                ecuaciones += 1
    # 180 iteraciones desarrolladas por 3 incognitas y 25 de LU: 565.
    assert ecuaciones > 500


def test_lu_cada_paso_aplica_su_operacion(monkeypatch, capsys):
    # La matriz entre corchetes de cada paso es la del paso anterior (A en el
    # primero) con f{q} += {lam} f{p}; las demas filas no cambian.
    for i, ejemplo in enumerate(EJEMPLOS["lu"]):
        titulo = ejemplo["titulo"]
        n = len(ejemplo["A"])
        lineas = _mostrar(monkeypatch, capsys, "lu", i)
        anterior = [[float(valor) for valor in fila] for fila in ejemplo["A"]]
        pasos = 0
        for posicion, linea in enumerate(lineas):
            paso = PASO.fullmatch(linea)
            if paso is None:
                continue
            pasos += 1
            assert int(paso.group(1)) == pasos, titulo
            q, p = int(paso.group(2)) - 1, int(paso.group(4)) - 1
            lam = float(paso.group(3))
            assert (int(paso.group(5)) - 1, int(paso.group(6)) - 1) == (q, p), linea
            assert float(paso.group(7)) == pytest.approx(-lam, abs=1e-12), linea
            matriz = []
            for fila in lineas[posicion + 1 : posicion + 1 + n]:
                tokens = fila.split()
                assert tokens[0] == "[" and tokens[-1] == "]", (titulo, fila)
                matriz.append([float(token) for token in tokens[1:-1]])
            for r in range(n):
                if r != q:
                    assert matriz[r] == anterior[r], (titulo, linea, r)
                    continue
                for j in range(n):
                    # Los cuatro numeros impresos (los dos elementos de f{q}, lam
                    # y el de f{p}) distan a lo sumo 5e-9 de los calculados.
                    termino = lam * anterior[p][j]
                    tol = 1.01 * 5e-9 * (2 + abs(lam) + abs(anterior[p][j]))
                    assert matriz[q][j] == pytest.approx(anterior[q][j] + termino, abs=tol), (
                        titulo, linea, j,
                    )
            anterior = matriz
        assert pasos == n * (n - 1) // 2, titulo


# BLOQUE 4. Propiedades con datos aleatorios y semilla fija.
SEMILLA = 20261129


def _dominantes():
    """240 sistemas estrictamente diagonal dominantes, 40 por cada n de 1 a 6.

    Fuera de la diagonal, valores en [-5, 5]; la diagonal supera a la suma de
    su fila por un margen en [1, 5]; b en [-10, 10]. Con esos rangos el factor
    de contraccion es como mucho 25/26, y 0.9808 en SOR con w = 0.5: desde
    ceros, la parada con 1e-10 llega antes de la iteracion 1306.
    """
    azar = random.Random(SEMILLA)
    sistemas = []
    for n in range(1, 7):
        for _ in range(40):
            A = [[azar.uniform(-5, 5) for _ in range(n)] for _ in range(n)]
            for i in range(n):
                suma = sum(abs(A[i][j]) for j in range(n) if j != i)
                A[i][i] = azar.choice([-1, 1]) * (suma + azar.uniform(1, 5))
            b = [azar.uniform(-10, 10) for _ in range(n)]
            sistemas.append((A, b))
    return sistemas


def _simetricas_definidas_positivas():
    """120 sistemas con A = M M^T + n I, 30 por cada n de 2 a 5; M en [-1, 1]."""
    azar = random.Random(SEMILLA)
    sistemas = []
    for n in range(2, 6):
        for _ in range(30):
            M = [[azar.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
            A = [
                [sum(M[i][k] * M[j][k] for k in range(n)) + (n if i == j else 0) for j in range(n)]
                for i in range(n)
            ]
            b = [azar.uniform(-10, 10) for _ in range(n)]
            sistemas.append((A, b))
    return sistemas


def _assert_converge_a_numpy(historial, A, b, tolerancia, tol, caso):
    k, x, error = historial[-1]
    assert error < tolerancia, (caso, k)
    assert x == pytest.approx(_con_numpy(A, b), abs=tol), (caso, k)


def test_aleatorio_dominantes_son_240_y_dominantes():
    sistemas = _dominantes()
    assert len(sistemas) == 240
    for n in range(1, 7):
        assert len([A for A, _ in sistemas if len(A) == n]) == 40, n
    for caso, (A, _) in enumerate(sistemas):
        assert es_diagonal_dominante(A) is True, caso


def test_aleatorio_dominantes_L_por_U_es_A():
    for caso, (A, _) in enumerate(_dominantes()):
        for variante in ["doolittle", "crout"]:
            L, U = factorizar_lu(A, variante)
            producto = np.array(L, dtype=float) @ np.array(U, dtype=float)
            assert producto == pytest.approx(np.array(A), abs=1e-8), (caso, variante)


def test_aleatorio_dominantes_resolver_lu_contra_numpy():
    for caso, (A, b) in enumerate(_dominantes()):
        esperado = _con_numpy(A, b)
        for variante in ["doolittle", "crout"]:
            assert resolver_lu(A, b, variante) == pytest.approx(esperado, abs=1e-8), (
                caso, variante,
            )


def test_aleatorio_dominantes_doolittle_y_crout_misma_x():
    for caso, (A, b) in enumerate(_dominantes()):
        assert resolver_lu(A, b, "doolittle") == pytest.approx(
            resolver_lu(A, b, "crout"), abs=1e-8
        ), caso


def test_aleatorio_dominantes_jacobi_converge():
    for caso, (A, b) in enumerate(_dominantes()):
        historial = jacobi(A, b, [0.0] * len(b), 1e-10, 2000)
        _assert_converge_a_numpy(historial, A, b, 1e-10, 1e-7, caso)


def test_aleatorio_dominantes_gauss_seidel_converge():
    for caso, (A, b) in enumerate(_dominantes()):
        historial = gauss_seidel(A, b, [0.0] * len(b), 1e-10, 2000)
        _assert_converge_a_numpy(historial, A, b, 1e-10, 1e-7, caso)


def test_aleatorio_dominantes_sor_w_menor_que_1_converge():
    # Solo 0 < w <= 1: con w > 1 la dominancia no garantiza la convergencia
    # en 2000 iteraciones.
    for caso, (A, b) in enumerate(_dominantes()):
        for w in [0.5, 0.8]:
            historial = gauss_seidel(A, b, [0.0] * len(b), 1e-10, 2000, w)
            _assert_converge_a_numpy(historial, A, b, 1e-10, 1e-7, (caso, w))


def test_aleatorio_spd_sor_converge():
    # En una matriz simetrica definida positiva SOR converge para todo w de
    # (0, 2).
    sistemas = _simetricas_definidas_positivas()
    assert len(sistemas) == 120
    for caso, (A, b) in enumerate(sistemas):
        for w in [0.3, 1.0, 1.5, 1.9]:
            historial = gauss_seidel(A, b, [0.0] * len(b), 1e-10, 20000, w)
            _assert_converge_a_numpy(historial, A, b, 1e-10, 1e-6, (caso, w))


def test_aleatorio_newton_vuelve_a_la_solucion():
    # Desde cada solucion de los 6 sistemas, desplazada hasta 0.05 por
    # componente (20 veces cada una), Newton vuelve a ella.
    azar = random.Random(SEMILLA)
    for ejemplo in EJEMPLOS["newton"]:
        titulo = ejemplo["titulo"]
        _, F, J, _ = SISTEMAS[ejemplo["sistema"]]
        _, solucion, error = newton_2x2(F, J, ejemplo["x0"], 1e-12)[-1]
        assert error < 1e-12, titulo
        for _ in range(20):
            x0 = [solucion[0] + azar.uniform(-0.05, 0.05), solucion[1] + azar.uniform(-0.05, 0.05)]
            _, x, error = newton_2x2(F, J, x0, 1e-10)[-1]
            assert error < 1e-10, (titulo, x0)
            assert x == pytest.approx(solucion, abs=1e-8), (titulo, x0)


# BLOQUE 5. Entradas limite en "Resolver un sistema propio", en caja negra.
def test_limite_lu_1x1():
    # 4x = 8. Doolittle: L = 1, U = 4, y = 8. Crout: L = 4, U = 1, y = 2.
    esperadas = {
        "1": [["1.000000"], ["4.000000"], ["8.000000"], ["2.000000"]],
        "2": [["4.000000"], ["1.000000"], ["2.000000"], ["2.000000"]],
    }
    for variante, filas in esperadas.items():
        lineas = _programa(_sesion("2", "1", variante, "1", "4", "8", "0", "0"))
        assert _filas_numericas(lineas, 1) == filas, variante


def test_limite_jacobi_1x1():
    # 4x = 8 desde 0: x1 = 2 con error 2 y x2 = 2 con error 0.
    lineas = _programa(_sesion("2", "2", "1", "4", "8", "", "", "", "0", "0"))
    assert _filas_de_tabla(lineas, 1) == [
        ["0", "0.000000", "-"],
        ["1", "2.000000", "2.000000"],
        ["2", "2.000000", "0.000000"],
    ]
    parada = _lineas_de_parada(lineas)
    assert len(parada) == 1
    assert parada[0].startswith("Convergió en 2 iteraciones")
    assert not any("diagonal dominante" in linea for linea in lineas)


def test_limite_lu_variante_3_se_vuelve_a_pedir():
    lineas = _programa(_sesion("2", "1", "3", "1", "1", "4", "8", "0", "0"))
    assert _filas_numericas(lineas, 1) == [
        ["1.000000"], ["4.000000"], ["8.000000"], ["2.000000"],
    ]


def test_limite_newton_logaritmo_producto_negativo():
    # Sistema 3, ln(xy) + x^2 y^2 = 8, desde (-1, 2): xy < 0.
    lineas = _programa(_sesion("2", "4", "3", "-1 2", "", "", "0", "0"))
    assert any("Error:" in linea for linea in lineas)
    # El menu de resolver se vuelve a mostrar despues del error.
    assert lineas.count("Resolver un sistema propio") == 2


def test_limite_valores_1e308_no_tumban_el_programa():
    # LU: la eliminacion desborda y U queda con -inf.
    lineas = _programa(
        _sesion("2", "1", "1", "2", "1e308 1e308", "1e308 -1e308", "1 1", "0", "0")
    )
    assert "x (solución de U x = y):" in lineas
    assert lineas.count("Resolver un sistema propio") == 2

    # A = [[1, 1e308], [1e308, 1]], b = x0 = (1, 1). Jacobi: k = 1 da
    # (-1e308, -1e308) y k = 2 da (inf, inf). Gauss-Seidel: x2 = inf en k = 1.
    sistema = ["2", "1 1e308", "1e308 1", "1 1", "1 1"]
    lineas = _programa(_sesion("2", "2", *sistema, "", "", "0", "0"))
    parada = _lineas_de_parada(lineas)
    assert len(parada) == 1
    assert parada[0].startswith("No convergió en 2 iteraciones")

    lineas = _programa(_sesion("2", "3", *sistema, "", "", "", "0", "0"))
    parada = _lineas_de_parada(lineas)
    assert len(parada) == 1
    assert parada[0].startswith("No convergió en 1 iteraciones")


# CAMBIO 1. Fin de entrada: el programa termina con "Programa terminado",
# codigo 0 y sin Traceback (lo comprueba _programa).
def _ultima_linea(lineas):
    return [linea for linea in lineas if linea != ""][-1]


def test_entrada_vacia_termina_con_programa_terminado():
    assert "Programa terminado" in _ultima_linea(_programa(""))


def test_entrada_cortada_termina_con_programa_terminado():
    # En cada menu, en una pregunta, a mitad de la matriz y tras un ejemplo.
    cortadas = [
        _sesion("1"),
        _sesion("2"),
        _sesion("2", "1"),
        _sesion("2", "2", "3", "3 -0,1 -0,2"),
        _sesion("1", "2"),
    ]
    for entrada in cortadas:
        assert "Programa terminado" in _ultima_linea(_programa(entrada)), entrada
