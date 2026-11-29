import math

from newton2x2 import SISTEMAS

LU = "FACTORIZACION_L_U_.pdf"
JACOBI = "JACOBI.pdf"
GAUSS_SEIDEL = "GAUS-SEIDEL.pdf"
SOR = "GAUS-SEIDEL_SOR.pdf"
NEWTON = "NEWTON-RAPHSON_2X2.pdf"

SIN_PARAMETROS = "La diapositiva no da w, x0 ni tolerancia: se usan w = 1.2, x0 = (0, 0, 0) y 1e-6."


def reordenar(A, b, orden):
    A2 = [list(A[i]) for i in orden]
    b2 = [b[i] for i in orden]
    return A2, b2


EJEMPLOS = {
    "lu": [
        {
            "titulo": "Semillero de robótica",
            "origen": LU + ", diapositiva 3",
            "enunciado": (
                "Con 410 mil pesos se compran 25 componentes entre sensores (x), servomotores (y)\n"
                "y placas Arduino (z), con un consumo total de 2030 mA.\n"
                "Precio: 9x + 14y + 38z = 410 ; cantidad: x + y + z = 25 ;\n"
                "consumo: 15x + 200y + 50z = 2030."
            ),
            "A": [[9, 14, 38], [1, 1, 1], [15, 200, 50]],
            "b": [410, 25, 2030],
            "nota": "",
        },
        {
            "titulo": "Factorización de una matriz",
            "origen": LU + ", diapositiva 7",
            "enunciado": "Factorizar A = LU con operaciones de fila. La diapositiva no da vector b.",
            "A": [[-2, 4, -1], [4, -5, 4], [-6, -3, -14]],
            "b": None,
            "nota": "",
        },
        {
            "titulo": "Sistema resuelto en clase",
            "origen": LU + ", diapositivas 8 a 10",
            "enunciado": "2x - 3y + z = 3 ; -4x + 9y + 2z = 4 ; 6x - 12y - 2z = -2.",
            "A": [[2, -3, 1], [-4, 9, 2], [6, -12, -2]],
            "b": [3, 4, -2],
            "nota": "",
        },
        {
            "titulo": "Fábrica de muebles",
            "origen": LU + ", diapositivas 11 y 12",
            "enunciado": (
                "Mesas (x), sillas (y) y estanterías (z) con 300 kg de madera, 240 kg de metal\n"
                "y 180 kg de vidrio.\n"
                "Madera: 5x + 2y + 4z = 300 ; metal: 3x + 2y + 4z = 240 ; vidrio: 2x + y + 3z = 180."
            ),
            "A": [[5, 2, 4], [3, 2, 4], [2, 1, 3]],
            "b": [300, 240, 180],
            "nota": (
                "La solución tiene un valor negativo (-15 sillas): con estos datos no hay una\n"
                "producción real que use exactamente todo el material. La diapositiva 12 no nombra\n"
                "el material de los 240 kg; se toma como metal."
            ),
        },
        {
            "titulo": "Ejercicio propuesto 1",
            "origen": LU + ", diapositiva 13",
            "enunciado": "-3x + 2y + z = -8 ; -6x + 7y = -3 ; 6x - 7y - z = 5.",
            "A": [[-3, 2, 1], [-6, 7, 0], [6, -7, -1]],
            "b": [-8, -3, 5],
            "nota": "",
        },
        {
            "titulo": "Ejercicio propuesto 2",
            "origen": LU + ", diapositiva 13",
            "enunciado": "3x - y + 3z = 1 ; -6x + 6y - 7z = -3 ; 9x + 13y + 3z = 5.",
            "A": [[3, -1, 3], [-6, 6, -7], [9, 13, 3]],
            "b": [1, -3, 5],
            "nota": "",
        },
    ],
    "jacobi": [
        {
            "titulo": "Sistema con un cero en la diagonal",
            "origen": JACOBI + ", diapositiva 13",
            "enunciado": "6x - 2y + z = 4.6 ; x + 4z = 14.5 ; -2x + 5y = 8.7.",
            "A": [[6, -2, 1], [1, 0, 4], [-2, 5, 0]],
            "b": [4.6, 14.5, 8.7],
            "orden": [0, 2, 1],
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "nota": (
                "Tal como está escrito tiene un cero en la diagonal (fila 2) y no se puede\n"
                "despejar. Se intercambian las filas 2 y 3 y queda diagonal dominante."
            ),
        },
        {
            "titulo": "Sistema diagonal dominante",
            "origen": JACOBI + ", diapositiva 13",
            "enunciado": "10x1 + x2 + 2x3 = 3 ; 4x1 + 6x2 - x3 = 9 ; -2x1 + 3x2 + 8x3 = 51.",
            "A": [[10, 1, 2], [4, 6, -1], [-2, 3, 8]],
            "b": [3, 9, 51],
            "orden": None,
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "nota": "",
        },
        {
            "titulo": "Sistema que hay que reordenar",
            "origen": JACOBI + ", diapositiva 13",
            "enunciado": "2x + 5y - 2z = -6 ; x - y - 3z = 6 ; 3x - y + z = 4.",
            "A": [[2, 5, -2], [1, -1, -3], [3, -1, 1]],
            "b": [-6, 6, 4],
            "orden": [2, 0, 1],
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "nota": (
                "Tal como está escrito no es diagonal dominante y Jacobi diverge. Se ordena\n"
                "como fila 3, fila 1, fila 2 y queda diagonal dominante."
            ),
        },
    ],
    "gauss_seidel": [
        {
            "titulo": "Racks de un datacenter",
            "origen": GAUSS_SEIDEL + ", diapositivas 13 y 14",
            "enunciado": (
                "Racks tipo A (x), B (y) y C (z) con 620 kW, 960 vCPU y 3500 TB exactos.\n"
                "Potencia: 8x + 5y + 6z = 620 ; cómputo: 16x + 8y + 12z = 960 ;\n"
                "almacenamiento: 20x + 80y + 40z = 3500."
            ),
            "A": [[8, 5, 6], [16, 8, 12], [20, 80, 40]],
            "b": [620, 960, 3500],
            "orden": None,
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "nota": (
                "La matriz no es diagonal dominante en ningún orden de filas y Gauss-Seidel no\n"
                "converge. La solución exacta, por LU, tiene un valor negativo (-300 racks tipo C)."
            ),
        },
        {
            "titulo": "Transistores, resistores y capacitores",
            "origen": GAUSS_SEIDEL + ", diapositiva 15",
            "enunciado": (
                "Transistores (x), resistores (y) y capacitores (z) con 960 unidades de cobre,\n"
                "510 de zinc y 610 de vidrio.\n"
                "Cobre: 8x + 2y + z = 960 ; zinc: 2x + 6y + z = 510 ; vidrio: x + 2y + 5z = 610."
            ),
            "A": [[8, 2, 1], [2, 6, 1], [1, 2, 5]],
            "b": [960, 510, 610],
            "orden": None,
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "nota": "La solución no es entera: los datos no dan una producción exacta.",
        },
        {
            "titulo": "Sistema que hay que reordenar",
            "origen": GAUSS_SEIDEL + ", diapositiva 16",
            "enunciado": "2x + 2y - 6z = -8 ; -3x - 5y + z = -20 ; 7x + y - 2z = 5.",
            "A": [[2, 2, -6], [-3, -5, 1], [7, 1, -2]],
            "b": [-8, -20, 5],
            "orden": [2, 1, 0],
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "nota": (
                "Tal como está escrito no es diagonal dominante y Gauss-Seidel diverge. Se\n"
                "intercambian las filas 1 y 3 y queda diagonal dominante."
            ),
        },
        {
            "titulo": "Sistema diagonal dominante",
            "origen": GAUSS_SEIDEL + ", diapositiva 16",
            "enunciado": "12x1 + 3x2 - 5x3 = 1 ; 3x1 - 8x2 - 3x3 = 1 ; 5x1 + 4x2 - 12x3 = 3.",
            "A": [[12, 3, -5], [3, -8, -3], [5, 4, -12]],
            "b": [1, 1, 3],
            "orden": None,
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "nota": "",
        },
    ],
    "sor": [
        {
            "titulo": "Sistema que hay que reordenar",
            "origen": SOR + ", diapositiva 7",
            "enunciado": "2x + 2y - 6z = -8 ; -3x - 5y + z = -20 ; 7x + y - 2z = 5.",
            "A": [[2, 2, -6], [-3, -5, 1], [7, 1, -2]],
            "b": [-8, -20, 5],
            "orden": [2, 1, 0],
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "w": 1.2,
            "nota": SIN_PARAMETROS + "\nSe intercambian las filas 1 y 3 para que sea diagonal dominante.",
        },
        {
            "titulo": "SOR con w = 1.25",
            "origen": SOR + ", diapositiva 7",
            "enunciado": (
                "4x1 + 3x2 = 24 ; 3x1 + 4x2 - x3 = 30 ; -x2 + 4x3 = -24.\n"
                "w = 1.25, valores iniciales (1, 1, 1) y exactitud de 7 decimales."
            ),
            "A": [[4, 3, 0], [3, 4, -1], [0, -1, 4]],
            "b": [24, 30, -24],
            "orden": None,
            "x0": [1, 1, 1],
            "tolerancia": 1e-7,
            "w": 1.25,
            "nota": (
                "No es estrictamente dominante (en la fila 2, 4 = 3 + 1) y aun así converge:\n"
                "el criterio es suficiente pero no necesario."
            ),
        },
        {
            "titulo": "Sistema diagonal dominante",
            "origen": SOR + ", diapositiva 7",
            "enunciado": "10x1 + x2 + 2x3 = 3 ; 4x1 + 6x2 - x3 = 9 ; -2x1 + 3x2 + 8x3 = 51.",
            "A": [[10, 1, 2], [4, 6, -1], [-2, 3, 8]],
            "b": [3, 9, 51],
            "orden": None,
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "w": 1.2,
            "nota": SIN_PARAMETROS,
        },
        {
            "titulo": "SOR con w = 1.2 y tolerancia 0.02",
            "origen": SOR + ", diapositiva 7",
            "enunciado": (
                "4x1 + x2 - x3 = 12 ; -x1 + 3x2 + x3 = -8 ; 2x1 + 2x2 + 5x3 = 14.\n"
                "w = 1.2, tolerancia menor a 0.02 y valores iniciales (1, 1, 1)."
            ),
            "A": [[4, 1, -1], [-1, 3, 1], [2, 2, 5]],
            "b": [12, -8, 14],
            "orden": None,
            "x0": [1, 1, 1],
            "tolerancia": 0.02,
            "w": 1.2,
            "nota": "",
        },
        {
            "titulo": "SOR con w = 1.2 y tolerancia 0.01",
            "origen": SOR + ", diapositiva 7",
            "enunciado": (
                "3x1 + x2 + x3 = 4 ; 3x1 + 3x2 + x3 = 0 ; x1 + x2 + 5x3 = 5.\n"
                "w = 1.2, tolerancia menor a 0.01 y valores iniciales (0, 0, 0)."
            ),
            "A": [[3, 1, 1], [3, 3, 1], [1, 1, 5]],
            "b": [4, 0, 5],
            "orden": None,
            "x0": [0, 0, 0],
            "tolerancia": 0.01,
            "w": 1.2,
            "nota": (
                'La tercera ecuación aparece en la diapositiva como "x1 + x2 + 52 = 5"; se toma\n'
                "como x1 + x2 + 5x3 = 5. No es diagonal dominante (fila 2) y aun así converge."
            ),
        },
        {
            "titulo": "Transistores, resistores y capacitores",
            "origen": SOR + ", diapositiva 8",
            "enunciado": (
                "Transistores (x), resistores (y) y capacitores (z) con 960 unidades de cobre,\n"
                "510 de zinc y 610 de vidrio.\n"
                "Cobre: 8x + 2y + z = 960 ; zinc: 2x + 6y + z = 510 ; vidrio: x + 2y + 5z = 610."
            ),
            "A": [[8, 2, 1], [2, 6, 1], [1, 2, 5]],
            "b": [960, 510, 610],
            "orden": None,
            "x0": [0, 0, 0],
            "tolerancia": 1e-6,
            "w": 1.2,
            "nota": SIN_PARAMETROS + "\nLa solución no es entera.",
        },
    ],
    "newton": [
        {
            "titulo": "Ejemplo resuelto en clase",
            "origen": NEWTON + ", diapositivas 5 a 7",
            "enunciado": SISTEMAS[0][0],
            "sistema": 0,
            "x0": [1.5, 3.5],
            "tolerancia": 1e-6,
            "nota": "",
        },
        {
            "titulo": "Sistema con seno y coseno",
            "origen": NEWTON + ", diapositiva 10",
            "enunciado": SISTEMAS[1][0],
            "sistema": 1,
            "x0": [1.0, 1.0],
            "tolerancia": 1e-6,
            "nota": "",
        },
        {
            "titulo": "Sistema con logaritmo",
            "origen": NEWTON + ", diapositiva 10",
            "enunciado": SISTEMAS[2][0],
            "sistema": 2,
            "x0": [2.0, 2.0],
            "tolerancia": 1e-6,
            "nota": "",
        },
        {
            "titulo": "Mezcla de dos sustancias químicas",
            "origen": NEWTON + ", diapositiva 10",
            "enunciado": SISTEMAS[3][0],
            "sistema": 3,
            "x0": [1.0, 1.0],
            "tolerancia": 1e-6,
            "nota": "",
        },
        {
            "titulo": "Sistema con ángulos",
            "origen": NEWTON + ", diapositiva 11",
            "enunciado": SISTEMAS[4][0],
            "sistema": 4,
            "x0": [math.pi / 9, math.pi / 6],
            "tolerancia": 1e-6,
            "nota": "Los ángulos están en radianes. La solución exacta es (0, pi/4).",
        },
        {
            "titulo": "Distancias a dos balizas",
            "origen": NEWTON + ", diapositiva 11",
            "enunciado": SISTEMAS[5][0],
            "sistema": 5,
            "x0": [1.0, 3.0],
            "tolerancia": 1e-6,
            "nota": (
                "La diapositiva no da punto inicial: se usa (1, 3). Las dos circunferencias se\n"
                "cortan en dos puntos; desde (3, -2) el método llega al otro,\n"
                "(3.185688, -1.676720)."
            ),
        },
    ],
}
