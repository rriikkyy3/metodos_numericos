import builtins
import re

import pytest

from ejemplos import EJEMPLOS, reordenar
from lu import resolver_lu
from presentacion import mostrar_ejemplo


METODOS = ["lu", "jacobi", "gauss_seidel", "sor", "newton"]

# Un valor a 6 decimales, como los imprime utilidades.imprimir_matriz. Cada
# fila de matriz y cada vector van solos en su línea, sin etiqueta.
VALOR = re.compile(r"-?\d+\.\d{6}")
# En la tabla, además, los valores de 1e6 o más van en notación científica
# (utilidades._formatear) y el error de k = 0 es "-".
VALOR_DE_TABLA = re.compile(r"-|-?\d+\.\d{6}(e[+-]\d+)?")

# k de parada de cada ejemplo, las de tests/test_ejemplos.py. El primero de
# Gauss-Seidel (racks) no converge.
K_DE_PARADA = {
    "jacobi": [17, 18, 31],
    "gauss_seidel": [None, 9, 8, 10],
    "sor": [11, 15, 25, 7, 5, 14],
    "newton": [4, 5, 5, 5, 5, 4],
}

# FACTORIZACION_L_U_.pdf, diapositiva 7.
L_DIAPOSITIVA_7 = [[1, 0, 0], [-2, 1, 0], [3, -5, 1]]
U_DIAPOSITIVA_7 = [[-2, 4, -1], [0, 3, 2], [0, 0, -1]]


def _todos():
    """Los 25 ejemplos del catalogo como (metodo, posicion, ejemplo)."""
    return [
        (metodo, i, ejemplo)
        for metodo in METODOS
        for i, ejemplo in enumerate(EJEMPLOS[metodo])
    ]


def _mostrar(monkeypatch, capsys, metodo, posicion, numero=None, total=None):
    """Llama a mostrar_ejemplo con input() prohibido; devuelve las lineas impresas."""

    def input_prohibido(*args):
        raise AssertionError("mostrar_ejemplo no debe llamar a input()")

    monkeypatch.setattr(builtins, "input", input_prohibido)
    ejemplos = EJEMPLOS[metodo]
    if numero is None:
        numero = posicion + 1
    if total is None:
        total = len(ejemplos)
    capsys.readouterr()
    assert mostrar_ejemplo(metodo, ejemplos[posicion], numero, total) is None
    return [linea.strip() for linea in capsys.readouterr().out.splitlines()]


def _es_fila_numerica(tokens, cantidad=None):
    """True si la linea son solo valores de 6 decimales (esa cantidad, si se da)."""
    if not tokens or (cantidad is not None and len(tokens) != cantidad):
        return False
    return all(VALOR.fullmatch(token) for token in tokens)


def _filas_numericas(lineas, cantidad=None):
    """Las lineas que son solo valores de 6 decimales, ya separadas en tokens."""
    return [linea.split() for linea in lineas if _es_fila_numerica(linea.split(), cantidad)]


def _es_fila_de_tabla(tokens, n):
    """Fila de la tabla de iteraciones: k entero, n valores y el error."""
    if len(tokens) != n + 2 or not tokens[0].isdigit():
        return False
    return all(VALOR_DE_TABLA.fullmatch(token) for token in tokens[1:])


def _columna_k(lineas, n):
    """La columna k de la tabla de iteraciones."""
    return [int(linea.split()[0]) for linea in lineas if _es_fila_de_tabla(linea.split(), n)]


def _empieza_por(lineas, tokens):
    """True si alguna linea empieza por esos tokens."""
    return any(linea.split()[: len(tokens)] == tokens for linea in lineas)


def _contiene(lineas, texto):
    return any(texto in linea for linea in lineas)


def _indice(lineas, condicion):
    """Posicion de la primera linea que cumple la condicion."""
    for i, linea in enumerate(lineas):
        if condicion(linea):
            return i
    raise AssertionError("ninguna linea cumple la condicion")


def _texto(filas):
    """Las filas como las imprime el programa: cada valor a 6 decimales."""
    return [[f"{valor:.6f}" for valor in fila] for fila in filas]


def _aumentada(A, b):
    return [[*fila, valor] for fila, valor in zip(A, b, strict=True)]


# Lo común a los 25 ejemplos.
def test_mostrar_ejemplo_encabezado_y_origen_en_los_25(monkeypatch, capsys):
    for metodo, i, ejemplo in _todos():
        lineas = [linea for linea in _mostrar(monkeypatch, capsys, metodo, i) if linea != ""]
        total = len(EJEMPLOS[metodo])
        assert lineas[0] == f"Ejemplo {i + 1} de {total}: {ejemplo['titulo']}", (metodo, i)
        assert lineas[1] == f"Origen: {ejemplo['origen']}", (metodo, i)


def test_mostrar_ejemplo_numero_y_total_son_los_argumentos(monkeypatch, capsys):
    ejemplo = EJEMPLOS["lu"][0]
    lineas = _mostrar(monkeypatch, capsys, "lu", 0, numero=7, total=9)
    assert f"Ejemplo 7 de 9: {ejemplo['titulo']}" in lineas
    assert not _contiene(lineas, "Ejemplo 1 de 6")


def test_mostrar_ejemplo_enunciado_en_los_25(monkeypatch, capsys):
    for metodo, i, ejemplo in _todos():
        lineas = _mostrar(monkeypatch, capsys, metodo, i)
        posicion = lineas.index(f"Origen: {ejemplo['origen']}")
        for esperada in ejemplo["enunciado"].splitlines():
            esperada = esperada.strip()
            if esperada == "":
                continue
            assert esperada in lineas[posicion + 1 :], (metodo, i, esperada)
            posicion = lineas.index(esperada, posicion + 1)


def test_mostrar_ejemplo_nota_solo_si_no_esta_vacia(monkeypatch, capsys):
    # "Nota: " más la primera línea de la nota, y las demás líneas debajo. El
    # bloque de la nota es lo último que se imprime.
    con_nota = 0
    for metodo, i, ejemplo in _todos():
        lineas = _mostrar(monkeypatch, capsys, metodo, i)
        notas = [linea for linea in lineas if linea.startswith("Nota:")]
        if ejemplo["nota"] == "":
            assert notas == [], (metodo, i)
            continue
        bloque = [linea.strip() for linea in ejemplo["nota"].splitlines()]
        bloque[0] = "Nota: " + bloque[0]
        assert notas == [bloque[0]], (metodo, i)
        inicio = lineas.index(bloque[0])
        assert [linea for linea in lineas[inicio:] if linea != ""] == bloque, (metodo, i)
        con_nota += 1
    assert 0 < con_nota < 25


def test_mostrar_ejemplo_no_llama_a_input_y_devuelve_none(monkeypatch, capsys):
    # _mostrar hace fallar input() y comprueba que mostrar_ejemplo devuelve None.
    for metodo, i, _ in _todos():
        assert _mostrar(monkeypatch, capsys, metodo, i) != [], (metodo, i)


def test_mostrar_ejemplo_matriz_aumentada_en_los_lineales(monkeypatch, capsys):
    # [A | b] una vez y, solo si hay orden, después la reordenada. Sin el
    # ejemplo de LU que no tiene b.
    vistos = 0
    for metodo in ["lu", "jacobi", "gauss_seidel", "sor"]:
        for i, ejemplo in enumerate(EJEMPLOS[metodo]):
            A, b = ejemplo["A"], ejemplo["b"]
            if b is None:
                continue
            esperadas = _aumentada(A, b)
            if ejemplo.get("orden") is not None:
                esperadas += _aumentada(*reordenar(A, b, ejemplo["orden"]))
            lineas = _mostrar(monkeypatch, capsys, metodo, i)
            assert _filas_numericas(lineas, len(A) + 1) == _texto(esperadas), ejemplo["titulo"]
            vistos += 1
    assert vistos == 18


# LU, FACTORIZACION_L_U_.pdf.
def test_mostrar_lu_3_diapositivas_8_a_10(monkeypatch, capsys):
    # y y x comprobados a mano: L y = b da (3, 10, -1) y U x = y da (4, 2, 1).
    lineas = _mostrar(monkeypatch, capsys, "lu", 2)
    assert _filas_numericas(lineas, 4)[0] == ["2.000000", "-3.000000", "1.000000", "3.000000"]
    # L, U, y, x.
    vectores = _filas_numericas(lineas, 3)
    assert len(vectores) == 8
    assert vectores[-2] == ["3.000000", "10.000000", "-1.000000"]
    assert vectores[-1] == ["4.000000", "2.000000", "1.000000"]


def test_mostrar_lu_2_solo_factoriza(monkeypatch, capsys):
    # Diapositiva 7, sin b: solo A, L y U. No hay y ni x.
    A = EJEMPLOS["lu"][1]["A"]
    lineas = _mostrar(monkeypatch, capsys, "lu", 1)
    vectores = _filas_numericas(lineas, 3)
    assert vectores == _texto(A + L_DIAPOSITIVA_7 + U_DIAPOSITIVA_7)
    assert ["3.000000", "-5.000000", "1.000000"] in vectores
    assert _filas_numericas(lineas, 4) == []


def test_mostrar_lu_4_muebles_solucion_negativa_y_nota(monkeypatch, capsys):
    # Diapositivas 11 y 12: la solución tiene -15 sillas y la nota lo explica.
    lineas = _mostrar(monkeypatch, capsys, "lu", 3)
    assert _filas_numericas(lineas, 3)[-1] == ["30.000000", "-15.000000", "45.000000"]
    assert any(linea.startswith("Nota:") for linea in lineas)


# Jacobi, Gauss-Seidel y SOR.
def test_mostrar_jacobi_1_reordenado(monkeypatch, capsys):
    # JACOBI.pdf, diapositiva 13, con las filas 2 y 3 intercambiadas.
    lineas = _mostrar(monkeypatch, capsys, "jacobi", 0)
    assert _filas_numericas(lineas, 4) == [
        ["6.000000", "-2.000000", "1.000000", "4.600000"],
        ["1.000000", "0.000000", "4.000000", "14.500000"],
        ["-2.000000", "5.000000", "0.000000", "8.700000"],
        ["6.000000", "-2.000000", "1.000000", "4.600000"],
        ["-2.000000", "5.000000", "0.000000", "8.700000"],
        ["1.000000", "0.000000", "4.000000", "14.500000"],
    ]
    assert _empieza_por(lineas, ["17", "0.900000", "2.100000", "3.400000"])
    assert _contiene(lineas, "Convergió")
    assert not _contiene(lineas, "No convergió")
    # La solución exacta por LU, en una línea.
    assert _filas_numericas(lineas, 3) == [["0.900000", "2.100000", "3.400000"]]


def test_mostrar_ejemplo_orden_del_contenido(monkeypatch, capsys):
    # Jacobi 1 tiene de todo: enunciado, orden y nota.
    ejemplo = EJEMPLOS["jacobi"][0]
    lineas = _mostrar(monkeypatch, capsys, "jacobi", 0)
    aumentadas = [i for i, linea in enumerate(lineas) if _es_fila_numerica(linea.split(), 4)]
    assert len(aumentadas) == 6
    enunciado = ejemplo["enunciado"].splitlines()[0].strip()
    posiciones = [
        _indice(lineas, lambda linea: linea.startswith("Ejemplo 1 de 3:")),
        _indice(lineas, lambda linea: linea.startswith("Origen:")),
        _indice(lineas, lambda linea: linea == enunciado),
        aumentadas[0],  # matriz original
        aumentadas[3],  # matriz reordenada
        _indice(lineas, lambda linea: _es_fila_de_tabla(linea.split(), 3)),
        _indice(lineas, lambda linea: linea.split()[:1] == ["17"]),
        _indice(lineas, lambda linea: "Convergió" in linea),
        _indice(lineas, lambda linea: _es_fila_numerica(linea.split(), 3)),
        _indice(lineas, lambda linea: linea.startswith("Nota:")),
    ]
    assert posiciones == sorted(set(posiciones))


def test_mostrar_racks_no_converge_tabla_hasta_k_10(monkeypatch, capsys):
    # GAUS-SEIDEL.pdf, diapositivas 13 y 14: se corren las 100 iteraciones y la
    # tabla se recorta a k = 10.
    lineas = _mostrar(monkeypatch, capsys, "gauss_seidel", 0)
    assert _contiene(lineas, "No convergió")
    assert not _contiene(lineas, "Convergió")
    assert _columna_k(lineas, 3) == list(range(11))
    assert _empieza_por(lineas, ["10"])
    assert not _empieza_por(lineas, ["11"])
    assert not _empieza_por(lineas, ["100"])
    assert _filas_numericas(lineas, 3) == [["215.000000", "140.000000", "-300.000000"]]


def test_mostrar_sor_2_w_1_25(monkeypatch, capsys):
    # GAUS-SEIDEL_SOR.pdf, diapositiva 7: con w = 1.25 se detiene en k = 15.
    lineas = _mostrar(monkeypatch, capsys, "sor", 1)
    assert _empieza_por(lineas, ["15", "3.000000", "4.000000", "-5.000000"])
    assert _contiene(lineas, "Convergió")
    assert not _contiene(lineas, "No convergió")


def test_mostrar_iterativos_tabla_completa_y_exacta(monkeypatch, capsys):
    # Los 12 que convergen: la tabla va de k = 0 a la k de parada, sin recortar,
    # y la solución exacta es la de resolver_lu.
    vistos = 0
    for metodo in ["jacobi", "gauss_seidel", "sor"]:
        for i, (ejemplo, k) in enumerate(zip(EJEMPLOS[metodo], K_DE_PARADA[metodo], strict=True)):
            if k is None:
                continue
            titulo = ejemplo["titulo"]
            n = len(ejemplo["A"])
            lineas = _mostrar(monkeypatch, capsys, metodo, i)
            assert _columna_k(lineas, n) == list(range(k + 1)), titulo
            assert _contiene(lineas, "Convergió"), titulo
            assert not _contiene(lineas, "No convergió"), titulo
            exactas = _filas_numericas(lineas, n)
            assert len(exactas) == 1, titulo
            exacta = [float(token) for token in exactas[0]]
            assert exacta == pytest.approx(resolver_lu(ejemplo["A"], ejemplo["b"]), abs=1e-6), titulo
            vistos += 1
    assert vistos == 12


# Newton, NEWTON-RAPHSON_2X2.pdf.
def test_mostrar_newton_5_cero_sin_signo(monkeypatch, capsys):
    # Diapositiva 11: converge a (0, pi/4) y el x de k = 5 sale negativo por
    # redondeo. Sin matriz ni solución exacta.
    lineas = _mostrar(monkeypatch, capsys, "newton", 4)
    assert _empieza_por(lineas, ["5", "0.000000", "0.785398"])
    assert _contiene(lineas, "Convergió")
    assert not _contiene(lineas, "No convergió")
    assert _filas_numericas(lineas) == []


def test_mostrar_newton_tabla_completa(monkeypatch, capsys):
    for i, (ejemplo, k) in enumerate(zip(EJEMPLOS["newton"], K_DE_PARADA["newton"], strict=True)):
        titulo = ejemplo["titulo"]
        lineas = _mostrar(monkeypatch, capsys, "newton", i)
        assert _columna_k(lineas, 2) == list(range(k + 1)), titulo
        assert _contiene(lineas, "Convergió"), titulo
        assert not _contiene(lineas, "No convergió"), titulo
