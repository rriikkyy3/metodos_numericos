import builtins

import numpy as np
import pytest

from utilidades import (
    convertir_fila,
    error_maximo,
    es_diagonal_dominante,
    imprimir_matriz,
    imprimir_tabla,
    leer_entero,
    leer_matriz,
    leer_numero,
    leer_vector,
)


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


# Newton 2x2 del cuaderno (docs/estado.md): de (1,5 ; 3,5) a (2,036 ; 2,844).
# |2,036 - 1,5| = 0,536 ; |2,844 - 3,5| = 0,656 -> maximo 0,656.
def test_error_maximo_newton2x2_cuaderno_primera_iteracion():
    assert error_maximo([2.036, 2.844], [1.5, 3.5]) == pytest.approx(0.656, abs=1e-12)


def test_error_maximo_acepta_arreglos_numpy():
    x_nuevo = np.array([2.036, 2.844])
    x_viejo = np.array([1.5, 3.5])
    assert error_maximo(x_nuevo, x_viejo) == pytest.approx(0.656, abs=1e-12)


def test_error_maximo_vectores_iguales():
    assert error_maximo([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0, abs=1e-12)


# Matrices sinteticas, verificadas a mano fila por fila.
def test_dominante_cumple_estricta():
    # 4 > 2 ; 5 > 3 ; 6 > 3
    assert es_diagonal_dominante([[4, 1, 1], [1, 5, 2], [1, 2, 6]]) is True


def test_dominante_no_cumple():
    # fila 1: 1 < 2
    assert es_diagonal_dominante([[1, 2], [3, 4]]) is False


def test_dominante_igualdad_no_cuenta():
    # fila 1: 2 = 2 (no estricta); filas 2 y 3 cumplen
    assert es_diagonal_dominante([[2, 1, 1], [1, 5, 2], [1, 2, 6]]) is False


def test_dominante_usa_valor_absoluto():
    # |-4| > 2 ; |-5| > 3 ; 6 > 3. Sin abs() en la diagonal daria False.
    assert es_diagonal_dominante([[-4, 1, 1], [1, -5, 2], [1, 2, 6]]) is True


def test_dominante_usa_valor_absoluto_fuera_de_la_diagonal():
    # fila 1: 4 < |-3| + |-3| = 6. Sin abs() en la suma daria 4 > -6 -> True.
    assert es_diagonal_dominante([[4, -3, -3], [1, 5, 2], [1, 2, 6]]) is False


# Lectura. Valores del caso Newton 2x2 (docs/estado.md) con coma decimal:
# J = [[6,5 ; 1,5], [36,75 ; 32,5]] y F(x0) = (-2,5 ; 1,625).
def test_convertir_fila_coma_decimal_jacobiano_newton():
    assert convertir_fila("6,5 1,5", 2) == pytest.approx([6.5, 1.5], abs=1e-12)


def test_convertir_fila_punto_decimal():
    assert convertir_fila("6.5 1.5", 2) == pytest.approx([6.5, 1.5], abs=1e-12)


def test_convertir_fila_negativo_f_newton():
    assert convertir_fila("-2,5 1,625", 2) == pytest.approx([-2.5, 1.625], abs=1e-12)


def test_convertir_fila_espacios_de_mas():
    assert convertir_fila("  36,75    32,5  ", 2) == pytest.approx([36.75, 32.5], abs=1e-12)


def test_convertir_fila_devuelve_float_nativo():
    fila = convertir_fila("4 1", 2)
    assert fila == pytest.approx([4.0, 1.0], abs=1e-12)
    assert all(type(v) is float for v in fila)


def test_convertir_fila_faltan_valores():
    with pytest.raises(ValueError):
        convertir_fila("6,5", 2)


def test_convertir_fila_sobran_valores():
    with pytest.raises(ValueError):
        convertir_fila("6,5 1,5 2", 2)


def test_convertir_fila_vacia():
    with pytest.raises(ValueError):
        convertir_fila("", 2)


def test_convertir_fila_solo_espacios():
    with pytest.raises(ValueError):
        convertir_fila("   ", 2)


def test_convertir_fila_valor_no_numerico():
    with pytest.raises(ValueError):
        convertir_fila("6,5 abc", 2)


def test_convertir_fila_rechaza_nan_e_inf():
    # float() acepta estos textos; el contrato los rechaza.
    for texto in ["nan 1", "inf 1", "-inf 1", "Infinity 1"]:
        with pytest.raises(ValueError):
            convertir_fila(texto, 2)


def test_convertir_fila_no_usa_input_ni_print(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, [])
    assert convertir_fila("6,5 1,5", 2) == pytest.approx([6.5, 1.5], abs=1e-12)
    assert llamadas == []
    assert capsys.readouterr().out == ""


def test_leer_vector_f_newton_primera_linea_valida(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["-2,5 1,625"])
    assert leer_vector(2) == pytest.approx([-2.5, 1.625], abs=1e-12)
    assert len(llamadas) == 1


def test_leer_vector_reintenta_tras_lineas_invalidas(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, ["", "-2,5", "-2,5 x", "-2,5 1,625"])
    assert leer_vector(2) == pytest.approx([-2.5, 1.625], abs=1e-12)
    assert len(llamadas) == 4
    assert capsys.readouterr().out != ""


def test_leer_matriz_jacobiano_newton(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["6,5 1,5", "36,75 32,5"])
    matriz = leer_matriz(2)
    assert len(matriz) == 2
    assert matriz[0] == pytest.approx([6.5, 1.5], abs=1e-12)
    assert matriz[1] == pytest.approx([36.75, 32.5], abs=1e-12)
    assert len(llamadas) == 2


def test_leer_matriz_devuelve_listas_sin_numpy(monkeypatch):
    _simular_input(monkeypatch, ["6,5 1,5", "36,75 32,5"])
    matriz = leer_matriz(2)
    assert type(matriz) is list
    assert len(matriz) == 2
    assert all(type(fila) is list for fila in matriz)


def test_leer_matriz_reintenta_solo_la_fila_invalida(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, ["6,5 1,5", "36,75", "36,75 32,5"])
    matriz = leer_matriz(2)
    assert matriz[0] == pytest.approx([6.5, 1.5], abs=1e-12)
    assert matriz[1] == pytest.approx([36.75, 32.5], abs=1e-12)
    assert len(llamadas) == 3
    assert capsys.readouterr().out != ""


# Sistema 3x3 de Chapra y Canale (docs/casos-de-prueba.md) con coma decimal.
def test_leer_matriz_3x3_chapra(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["3 -0,1 -0,2", "0,1 7 -0,3", "0,3 -0,2 10"])
    matriz = leer_matriz(3)
    assert len(matriz) == 3
    assert matriz[0] == pytest.approx([3.0, -0.1, -0.2], abs=1e-12)
    assert matriz[1] == pytest.approx([0.1, 7.0, -0.3], abs=1e-12)
    assert matriz[2] == pytest.approx([0.3, -0.2, 10.0], abs=1e-12)
    assert len(llamadas) == 3


def test_leer_vector_3_chapra(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["7,85 -19,3 71,4"])
    assert leer_vector(3) == pytest.approx([7.85, -19.3, 71.4], abs=1e-12)
    assert len(llamadas) == 1


# Tabla de iteraciones. Gauss-Seidel 3x3 de Chapra (docs/casos-de-prueba.md);
# errores recalculados a mano: 7.005610 y 0.373890.
HISTORIAL_CHAPRA = [
    (0, [0, 0, 0], None),
    (1, [2.616667, -2.794524, 7.005610], 7.005610),
    (2, [2.990557, -2.499625, 7.000291], 0.373890),
]

TABLA_CHAPRA = [
    ["k", "x1", "x2", "x3", "error"],
    ["0", "0.000000", "0.000000", "0.000000", "-"],
    ["1", "2.616667", "-2.794524", "7.005610", "7.005610"],
    ["2", "2.990557", "-2.499625", "7.000291", "0.373890"],
]


def _lineas_impresas(capsys):
    return capsys.readouterr().out.splitlines()


def test_imprimir_tabla_gauss_seidel_chapra(capsys):
    imprimir_tabla(HISTORIAL_CHAPRA)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == TABLA_CHAPRA


def test_imprimir_tabla_numero_de_lineas(capsys):
    imprimir_tabla(HISTORIAL_CHAPRA)
    assert len(_lineas_impresas(capsys)) == 1 + len(HISTORIAL_CHAPRA)


def test_imprimir_tabla_lineas_misma_longitud(capsys):
    imprimir_tabla(HISTORIAL_CHAPRA)
    assert len({len(linea) for linea in _lineas_impresas(capsys)}) == 1


# Newton 2x2 (docs/estado.md): k = 1 en (2.03603 ; 2.84388), error 0.65612.
def test_imprimir_tabla_newton_5_decimales(capsys):
    historial = [
        (0, [1.5, 3.5], None),
        (1, [2.03603, 2.84388], 0.65612),
    ]
    imprimir_tabla(historial, decimales=5)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [
        ["k", "x1", "x2", "error"],
        ["0", "1.50000", "3.50000", "-"],
        ["1", "2.03603", "2.84388", "0.65612"],
    ]


def test_imprimir_tabla_acepta_arreglos_numpy(capsys):
    historial = [(k, np.array(x, dtype=float), error) for k, x, error in HISTORIAL_CHAPRA]
    imprimir_tabla(historial)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == TABLA_CHAPRA


def test_imprimir_tabla_devuelve_none_sin_input(monkeypatch):
    llamadas = _simular_input(monkeypatch, [])
    assert imprimir_tabla(HISTORIAL_CHAPRA) is None
    assert llamadas == []


def test_imprimir_tabla_alineada_con_k_de_dos_digitos(capsys):
    # Valores arbitrarios: solo importa la alineacion.
    historial = [(0, [0.0, 0.0], None)]
    historial += [(k, [k * 0.5, -k * 1.25], 1.0 / k) for k in range(1, 11)]
    imprimir_tabla(historial)
    lineas = _lineas_impresas(capsys)
    assert len(lineas) == 12
    assert len({len(linea) for linea in lineas}) == 1
    assert lineas[-1].split()[0] == "10"


# leer_numero.
def test_leer_numero_coma_decimal(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["2,5"])
    valor = leer_numero("Valor: ")
    assert valor == pytest.approx(2.5, abs=1e-12)
    assert type(valor) is float
    assert len(llamadas) == 1


def test_leer_numero_punto_decimal(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["2.5"])
    assert leer_numero("Valor: ") == pytest.approx(2.5, abs=1e-12)
    assert len(llamadas) == 1


def test_leer_numero_negativo(monkeypatch):
    _simular_input(monkeypatch, ["-0,1"])
    assert leer_numero("Valor: ") == pytest.approx(-0.1, abs=1e-12)


def test_leer_numero_devuelve_float_nativo(monkeypatch):
    _simular_input(monkeypatch, ["4"])
    valor = leer_numero("Valor: ")
    assert valor == pytest.approx(4.0, abs=1e-12)
    assert type(valor) is float


def test_leer_numero_reintenta_tras_invalidos(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, ["abc", "1 2", "nan", "inf", "", "   ", "2,5"])
    assert leer_numero("Valor: ") == pytest.approx(2.5, abs=1e-12)
    assert len(llamadas) == 7
    assert capsys.readouterr().out != ""


def test_leer_numero_vacia_con_por_defecto(monkeypatch):
    for linea in ["", "   "]:
        llamadas = _simular_input(monkeypatch, [linea])
        valor = leer_numero("Valor: ", por_defecto=1)
        assert valor == pytest.approx(1.0, abs=1e-12)
        assert type(valor) is float
        assert len(llamadas) == 1


# leer_entero.
def test_leer_entero_valido(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["3"])
    valor = leer_entero("n: ")
    assert valor == 3
    assert type(valor) is int
    assert len(llamadas) == 1


def test_leer_entero_reintenta_tras_invalidos(monkeypatch, capsys):
    # "0" es invalido porque minimo vale 1 por defecto.
    llamadas = _simular_input(monkeypatch, ["abc", "2,5", "3.0", "0", "", "3"])
    assert leer_entero("n: ") == 3
    assert len(llamadas) == 6
    assert capsys.readouterr().out != ""


def test_leer_entero_minimo_0_acepta_0(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["0"])
    valor = leer_entero("n: ", minimo=0)
    assert valor == 0
    assert type(valor) is int
    assert len(llamadas) == 1


def test_leer_entero_vacia_con_por_defecto(monkeypatch):
    llamadas = _simular_input(monkeypatch, [""])
    valor = leer_entero("n: ", por_defecto=100)
    assert valor == 100
    assert type(valor) is int
    assert len(llamadas) == 1


# leer_entero con maximo: un valor mayor se rechaza y se vuelve a pedir.
def test_leer_entero_maximo_rechaza_mayores_y_acepta_el_limite(monkeypatch, capsys):
    llamadas = _simular_input(monkeypatch, ["11", "10"])
    valor = leer_entero("n: ", maximo=10)
    assert valor == 10
    assert type(valor) is int
    assert len(llamadas) == 2
    assert capsys.readouterr().out != ""


def test_leer_entero_minimo_y_maximo_juntos(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["0", "11", "5"])
    assert leer_entero("n: ", minimo=1, maximo=10) == 5
    assert len(llamadas) == 3


def test_leer_entero_sin_maximo_no_limita(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["1000000"])
    assert leer_entero("n: ") == 1000000
    assert len(llamadas) == 1


def test_leer_entero_maximo_cuarto_argumento_posicional(monkeypatch):
    # Orden de la firma: mensaje, minimo, por_defecto, maximo.
    llamadas = _simular_input(monkeypatch, [""])
    assert leer_entero("k: ", 1, 100, 1000) == 100
    assert len(llamadas) == 1
    llamadas = _simular_input(monkeypatch, ["1001", "1000"])
    assert leer_entero("k: ", 1, 100, 1000) == 1000
    assert len(llamadas) == 2


# imprimir_matriz. L de Doolittle del sistema de Chapra (docs/casos-de-prueba.md).
L_DOOLITTLE_CHAPRA = [[1.0, 0.0, 0.0], [0.03333333, 1.0, 0.0], [0.1, -0.02712994, 1.0]]

MATRIZ_L_DOOLITTLE = [
    ["1.000000", "0.000000", "0.000000"],
    ["0.033333", "1.000000", "0.000000"],
    ["0.100000", "-0.027130", "1.000000"],
]


def test_imprimir_matriz_L_doolittle_chapra(capsys):
    imprimir_matriz(L_DOOLITTLE_CHAPRA)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == MATRIZ_L_DOOLITTLE


def test_imprimir_matriz_numero_de_lineas(capsys):
    imprimir_matriz(L_DOOLITTLE_CHAPRA)
    assert len(_lineas_impresas(capsys)) == 3


def test_imprimir_matriz_lineas_misma_longitud(capsys):
    imprimir_matriz(L_DOOLITTLE_CHAPRA)
    assert len({len(linea) for linea in _lineas_impresas(capsys)}) == 1


def test_imprimir_matriz_2_decimales(capsys):
    A = [[3.0, -0.1, -0.2], [0.1, 7.0, -0.3], [0.3, -0.2, 10.0]]
    imprimir_matriz(A, decimales=2)
    lineas = _lineas_impresas(capsys)
    assert [linea.split() for linea in lineas] == [
        ["3.00", "-0.10", "-0.20"],
        ["0.10", "7.00", "-0.30"],
        ["0.30", "-0.20", "10.00"],
    ]
    assert len({len(linea) for linea in lineas}) == 1


def test_imprimir_matriz_acepta_arreglo_numpy(capsys):
    imprimir_matriz(np.array(L_DOOLITTLE_CHAPRA))
    assert [linea.split() for linea in _lineas_impresas(capsys)] == MATRIZ_L_DOOLITTLE


def test_imprimir_matriz_una_fila(capsys):
    # b de Chapra como matriz de una fila.
    imprimir_matriz([[7.85, -19.3, 71.4]])
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [
        ["7.850000", "-19.300000", "71.400000"],
    ]


def test_imprimir_matriz_devuelve_none_sin_input(monkeypatch):
    llamadas = _simular_input(monkeypatch, [])
    assert imprimir_matriz(L_DOOLITTLE_CHAPRA) is None
    assert llamadas == []


# Valores grandes. Jacobi divergente con A = [[1, 2, 3]] * 3, b = x0 = [1, 2, 3].
# Forma cerrada: s = x + 2y + 3z cumple s' = 6 - 2s, de donde
# x_k = -3 - k + 4(-2)^k ; y_k = 2(-2)^k ; z_k = 3 + (k - 4 + 4(-2)^k) / 3.
# k = 15: [-131090, -65536, -43684], error 196609.
# k = 18: [1048555, 524288, 349533], error 1572863.
def _historial_divergente():
    # Importado aqui para que un fallo de iterativos.py solo afecte a estos tests.
    from iterativos import jacobi

    return jacobi([[1, 2, 3], [1, 2, 3], [1, 2, 3]], [1, 2, 3], [1, 2, 3], 1e-6, max_iteraciones=20)


def test_imprimir_tabla_valores_grandes_5_tokens_por_linea(capsys):
    imprimir_tabla(_historial_divergente())
    lineas = _lineas_impresas(capsys)
    assert len(lineas) == 22
    assert all(len(linea.split()) == 5 for linea in lineas)


def test_imprimir_tabla_fila_6_cifras_negativa(capsys):
    # "-131090.000000" mide 14 caracteres: con ancho fijo se pegaba a k.
    imprimir_tabla(_historial_divergente())
    lineas = _lineas_impresas(capsys)
    assert lineas[1 + 15].split() == [
        "15", "-131090.000000", "-65536.000000", "-43684.000000", "196609.000000",
    ]


def test_imprimir_tabla_notacion_cientifica(capsys):
    imprimir_tabla(_historial_divergente())
    lineas = _lineas_impresas(capsys)
    assert lineas[1 + 18].split() == [
        "18", "1.048555e+06", "524288.000000", "349533.000000", "1.572863e+06",
    ]


def test_imprimir_tabla_valores_grandes_misma_longitud(capsys):
    imprimir_tabla(_historial_divergente())
    assert len({len(linea) for linea in _lineas_impresas(capsys)}) == 1


def test_imprimir_tabla_inf_y_nan(capsys):
    inf, nan = float("inf"), float("nan")
    historial = [
        (0, [1.0, 2.0, 3.0], None),
        (1, [inf, -inf, nan], inf),
        (2, [nan, 1.0, -2.0], nan),
    ]
    imprimir_tabla(historial)
    lineas = _lineas_impresas(capsys)
    assert len(lineas) == 4
    assert all(len(linea.split()) == 5 for linea in lineas)
    assert len({len(linea) for linea in lineas}) == 1


MATRIZ_GRANDE = [[1.0, -0.02713, 2.5], [-131090.0, 1048555.0, 0.1]]


def test_imprimir_matriz_valores_grandes(capsys):
    imprimir_matriz(MATRIZ_GRANDE)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [
        ["1.000000", "-0.027130", "2.500000"],
        ["-131090.000000", "1.048555e+06", "0.100000"],
    ]


def test_imprimir_matriz_valores_grandes_misma_longitud(capsys):
    imprimir_matriz(MATRIZ_GRANDE)
    lineas = _lineas_impresas(capsys)
    assert len(lineas) == 2
    assert len({len(linea) for linea in lineas}) == 1


def test_imprimir_matriz_inf_y_nan(capsys):
    inf, nan = float("inf"), float("nan")
    imprimir_matriz([[inf, 1.0], [nan, -inf]])
    lineas = _lineas_impresas(capsys)
    assert len(lineas) == 2
    assert all(len(linea.split()) == 2 for linea in lineas)
    assert len({len(linea) for linea in lineas}) == 1


def test_imprimir_matriz_umbral_1e6(capsys):
    # >= 1e6 en valor absoluto: notacion cientifica.
    imprimir_matriz([[1e6, -1e6, 999999.5]])
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [
        ["1.000000e+06", "-1.000000e+06", "999999.500000"],
    ]


# leer_vector con por_defecto.
def test_leer_vector_vacia_con_por_defecto(monkeypatch):
    por_defecto = [0, 0, 0]
    for linea in ["", "   "]:
        llamadas = _simular_input(monkeypatch, [linea])
        x0 = leer_vector(3, "x0: ", por_defecto)
        assert x0 == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
        assert type(x0) is list
        assert all(type(v) is float for v in x0)
        assert len(llamadas) == 1
        assert x0 is not por_defecto


def test_leer_vector_con_por_defecto_acepta_valores(monkeypatch):
    llamadas = _simular_input(monkeypatch, ["1 2,5 -3"])
    assert leer_vector(3, "x0: ", [0, 0, 0]) == pytest.approx([1.0, 2.5, -3.0], abs=1e-12)
    assert len(llamadas) == 1


# Cero negativo: un valor que se redondea a cero se imprime sin signo.
def test_imprimir_tabla_cero_negativo_sin_signo(capsys):
    historial = [
        (0, [-1e-9, 1.0], None),
        (1, [-0.0, 2.0], 1.0),
    ]
    imprimir_tabla(historial)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [
        ["k", "x1", "x2", "error"],
        ["0", "0.000000", "1.000000", "-"],
        ["1", "0.000000", "2.000000", "1.000000"],
    ]


def test_imprimir_matriz_cero_negativo_sin_signo(capsys):
    # -4e-7 se redondea a cero con 6 decimales; -0.004, con 2.
    imprimir_matriz([[-1e-9, -0.0, -4e-7]])
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [
        ["0.000000", "0.000000", "0.000000"],
    ]
    imprimir_matriz([[-0.004, 1.5]], decimales=2)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [["0.00", "1.50"]]


def test_imprimir_negativo_que_no_redondea_a_cero_conserva_signo(capsys):
    # -6e-7 se redondea a -0.000001 y -0.006 a -0.01: el signo se queda.
    imprimir_matriz([[-6e-7, -0.5]])
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [["-0.000001", "-0.500000"]]
    imprimir_matriz([[-0.006, -0.5]], decimales=2)
    assert [linea.split() for linea in _lineas_impresas(capsys)] == [["-0.01", "-0.50"]]
    imprimir_tabla([(0, [-6e-7, 1.0], None)])
    assert _lineas_impresas(capsys)[1].split() == ["0", "-0.000001", "1.000000", "-"]
