# Métodos numéricos

Proyecto del curso de Análisis Numérico. Es una aplicación de consola en Python
que resuelve sistemas de ecuaciones con cuatro métodos:

- Factorización LU (Doolittle, sin pivoteo).
- Jacobi.
- Gauss-Seidel, con sobrerrelajación (SOR).
- Newton-Raphson para sistemas no lineales 2x2.

El programa trae resueltos los 25 ejemplos y ejercicios de las presentaciones
del curso. No hay que teclear ningún dato para verlos.

## Requisitos

Python 3.6 o posterior. El programa no usa ninguna biblioteca externa: no hay
que instalar nada más.

## Cómo ejecutarlo

### Windows

1. Descargue el proyecto desde <https://github.com/rriikkyy3/metodos_numericos> (botón **Code**, opción
   **Download ZIP**) y descomprímalo.
2. Abra la carpeta y haga doble clic en `ejecutar.bat`.

Ese archivo comprueba que el equipo tenga Python 3 y abre el programa. No
instala nada. Si no encuentra Python, explica cómo instalarlo.

También se puede abrir a mano, desde una terminal en la carpeta del proyecto:

```text
py main.py
```

### macOS y Linux

Desde una terminal en la carpeta del proyecto:

```sh
./ejecutar.sh
```

o directamente:

```sh
python3 main.py
```

## Qué va a ver

```text
Métodos numéricos
1. Ver los casos de clase resueltos
2. Resolver un sistema propio
0. Salir
```

- **Opción 1.** Se elige un método y el programa muestra, uno por uno, los
  ejemplos de ese método: de qué diapositiva sale, el enunciado, el sistema, la
  resolución y, cuando hace falta, una nota. Con Enter se pasa al siguiente.
- **Opción 2.** Permite teclear un sistema cualquiera y resolverlo con el método
  que se elija. Los números se pueden escribir con coma o con punto decimal.

## Los ejemplos incluidos

| Método             | Ejemplos | Presentación             |
| ------------------ | -------- | ------------------------ |
| Factorización LU   | 6        | `FACTORIZACION_L_U_.pdf` |
| Jacobi             | 3        | `JACOBI.pdf`             |
| Gauss-Seidel       | 4        | `GAUS-SEIDEL.pdf`        |
| SOR                | 6        | `GAUS-SEIDEL_SOR.pdf`    |
| Newton-Raphson 2x2 | 6        | `NEWTON-RAPHSON_2X2.pdf` |

Algunos ejemplos llevan una nota en pantalla: los que hay que reordenar para
que sean diagonal dominantes, el que no converge con Gauss-Seidel y los
problemas cuyo resultado no es entero o es negativo.

## Archivos

| Archivo           | Contenido                                               |
| ----------------- | ------------------------------------------------------- |
| `main.py`         | Los menús                                               |
| `ejemplos.py`     | El catálogo de ejemplos de clase                        |
| `presentacion.py` | Cómo se muestra cada ejemplo                            |
| `lu.py`           | Factorización LU y sustituciones                        |
| `iterativos.py`   | Jacobi, Gauss-Seidel y SOR                              |
| `newton2x2.py`    | Newton-Raphson 2x2 y los sistemas no lineales del curso |
| `utilidades.py`   | Lectura por consola, tablas y criterios                 |
| `tests/`          | Pruebas automáticas                                     |

## Pruebas (opcional)

Las pruebas sí necesitan dos bibliotecas, NumPy y pytest:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q
```
