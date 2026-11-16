import builtins

from main import main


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


def _ejecutar(monkeypatch, capsys, respuestas):
    """Corre main() con esas respuestas; devuelve la salida y el numero de llamadas."""
    llamadas = _simular_input(monkeypatch, respuestas)
    assert main() is None
    return capsys.readouterr().out, len(llamadas)


# Sistema 3x3 de Chapra y Canale (docs/casos-de-prueba.md) con coma decimal.
FILAS_A = ["3 -0,1 -0,2", "0,1 7 -0,3", "0,3 -0,2 10"]
B = "7,85 -19,3 71,4"
X_CHAPRA = ["3.000000", "-2.500000", "7.000000"]

LU_DOOLITTLE = ["1", "1", "3", *FILAS_A, B]
NEWTON_POR_DEFECTO = ["4", "1,5 3,5", "", ""]


def test_main_lu_doolittle_chapra(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, [*LU_DOOLITTLE, "0"])
    assert llamadas == 8
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())
    # f32 de L.
    assert "-0.027130" in salida.split()


def test_main_lu_crout_chapra(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "2", "3", *FILAS_A, B, "0"])
    assert llamadas == 8
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())
    # u23 de U.
    assert "-0.041885" in salida.split()


def test_main_jacobi_chapra_por_defecto(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "", "", "0"]
    )
    assert llamadas == 10
    assert _empieza_por(salida, ["7", *X_CHAPRA])
    assert "Convergió" in salida
    assert "No convergió" not in salida
    assert "diagonal dominante" not in salida


def test_main_gauss_seidel_chapra_por_defecto(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["3", "3", *FILAS_A, B, "0 0 0", "", "", "", "0"]
    )
    assert llamadas == 11
    assert _empieza_por(salida, ["5", *X_CHAPRA])
    assert "Convergió" in salida


def test_main_sor_w_1_2_chapra(monkeypatch, capsys):
    # Fila k = 12 confirmada con un script de Ricardo.
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["3", "3", *FILAS_A, B, "0 0 0", "", "", "1,2", "0"]
    )
    assert llamadas == 11
    assert _empieza_por(salida, ["12", *X_CHAPRA])


def test_main_newton_cuaderno_por_defecto(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, [*NEWTON_POR_DEFECTO, "0"])
    assert llamadas == 5
    assert _empieza_por(salida, ["4", "2.000000", "3.000000"])
    assert "Convergió" in salida


def test_main_jacobi_no_converge(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["2", "3", *FILAS_A, B, "0 0 0", "", "2", "0"]
    )
    assert llamadas == 10
    assert "No convergió" in salida


def test_main_jacobi_no_dominante_avisa(monkeypatch, capsys):
    # Chapra con las filas 1 y 2 intercambiadas.
    respuestas = [
        "2", "3", "0,1 7 -0,3", "3 -0,1 -0,2", "0,3 -0,2 10", "-19,3 7,85 71,4",
        "0 0 0", "", "3", "0",
    ]
    salida, llamadas = _ejecutar(monkeypatch, capsys, respuestas)
    assert llamadas == 10
    assert "diagonal dominante" in salida


def test_main_lu_pivote_cero_muestra_error(monkeypatch, capsys):
    # b se lee antes de factorizar.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["1", "1", "2", "0 1", "1 1", "1 1", "0"])
    assert llamadas == 7
    assert "Error:" in salida


def test_main_sor_w_2_muestra_error(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, ["3", "3", *FILAS_A, B, "0 0 0", "", "", "2", "0"]
    )
    assert llamadas == 11
    assert "Error:" in salida


def test_main_newton_jacobiano_singular_muestra_error(monkeypatch, capsys):
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "0 0", "", "", "0"])
    assert llamadas == 5
    assert "Error:" in salida


def test_main_opcion_invalida(monkeypatch, capsys):
    _, llamadas = _ejecutar(monkeypatch, capsys, ["9", "x", "0"])
    assert llamadas == 3


def test_main_dos_opciones_seguidas(monkeypatch, capsys):
    salida, llamadas = _ejecutar(
        monkeypatch, capsys, [*LU_DOOLITTLE, *NEWTON_POR_DEFECTO, "0"]
    )
    assert llamadas == 12
    assert any(linea.split() == X_CHAPRA for linea in salida.splitlines())
    assert _empieza_por(salida, ["4", "2.000000", "3.000000"])


def test_main_jacobi_x0_por_defecto(monkeypatch, capsys):
    # "" en x0: vector de ceros por defecto.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["2", "3", *FILAS_A, B, "", "", "", "0"])
    assert llamadas == 10
    assert _empieza_por(salida, ["7", *X_CHAPRA])
    assert "Convergió" in salida


def test_main_newton_x0_sin_por_defecto(monkeypatch, capsys):
    # En Newton, la linea vacia en x0 se rechaza y se vuelve a pedir.
    salida, llamadas = _ejecutar(monkeypatch, capsys, ["4", "", "1,5 3,5", "", "", "0"])
    assert llamadas == 6
    assert _empieza_por(salida, ["4", "2.000000", "3.000000"])
    assert "Convergió" in salida
