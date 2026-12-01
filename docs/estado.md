# Estado del proyecto

Última actualización: 2026-11-29 (UTC-5)

## Qué es

Proyecto libre de Análisis Numérico: aplicación de consola en Python con
Factorización LU, Jacobi, Gauss-Seidel (con SOR) y Newton-Raphson para
sistemas no lineales 2x2. Sin instrucciones del profesor sobre lenguaje
ni entrega.

## Entorno [VERIFICADO 2026-11-15]

- Carpeta: ~/DevSu/Dev/AN/metodos_numericos (repos clonados van al lado, en ~/DevSu/Dev/AN)
- Python 3.14.6 de Homebrew, en .venv (creado con /opt/homebrew/bin/python3)
- NumPy 2.5.5, pytest 9.2.0, pip 26.3
- VS Code con Python, Pylance y debugpy. Prettier formatea Markdown al guardar.
- Git en main, publicado en https://github.com/rriikkyy3/metodos_numericos (público). Último commit de código: 3cfbec6.
- OJO: fuera del .venv, `python3` es el 3.9.6 de Apple

## Fases

| Fase | Contenido                                                                        | Estado             |
| ---- | -------------------------------------------------------------------------------- | ------------------ |
| 0    | Entorno, docs y agente AN                                                        | Hecho (2026-11-15) |
| 1    | utilidades.py: criterio de parada, dominancia, leer matriz, tabla de iteraciones | Hecho (2026-11-15) |
| 2    | lu.py: factorización LU y sustituciones                                          | Hecho (2026-11-15) |
| 3    | iterativos.py: Jacobi y Gauss-Seidel, con dominancia diagonal                    | Hecho (2026-11-15) |
| 4    | SOR: parámetro w en Gauss-Seidel (w = 1 es Gauss-Seidel)                         | Hecho (2026-11-15) |
| 5    | newton2x2.py: F, jacobiano e inversa 2x2                                         | Hecho (2026-11-15) |
| 6    | main.py: menú de consola                                                         | Hecho (2026-11-16) |

## Fase 1: detalle

| Función                              | Archivo       | Estado          |
| ------------------------------------ | ------------- | --------------- |
| error_maximo(x_nuevo, x_viejo)       | utilidades.py | Hecha, 3 tests  |
| es_diagonal_dominante(A)             | utilidades.py | Hecha, 5 tests  |
| convertir_fila(texto, n)             | utilidades.py | Hecha, 12 tests |
| leer_vector(n, mensaje)              | utilidades.py | Hecha, 3 tests  |
| leer_matriz(n)                       | utilidades.py | Hecha, 4 tests  |
| imprimir_tabla(historial, decimales) | utilidades.py | Hecha, 7 tests  |

## Fase 2: detalle

| Función                     | Archivo | Estado |
| --------------------------- | ------- | ------ |
| factorizar_lu(A, variante)  | lu.py   | Hecha  |
| sustitucion_adelante(L, b)  | lu.py   | Hecha  |
| sustitucion_atras(U, d)     | lu.py   | Hecha  |
| resolver_lu(A, b, variante) | lu.py   | Hecha  |

Variantes: Doolittle y Crout, sin pivoteo. 25 tests en tests/test_lu.py.

## Fase 3: detalle

| Función                                             | Archivo       | Estado |
| --------------------------------------------------- | ------------- | ------ |
| jacobi(A, b, x0, tolerancia, max_iteraciones)       | iterativos.py | Hecha  |
| gauss_seidel(A, b, x0, tolerancia, max_iteraciones) | iterativos.py | Hecha  |

Devuelven el historial (k, x, error). 14 tests en tests/test_iterativos.py.

## Fase 4: detalle

SOR es el parámetro w de gauss_seidel(A, b, x0, tolerancia, max_iteraciones, w), con w = 1 por defecto.
Un w fuera del intervalo abierto (0, 2) lanza ValueError. 6 tests más en tests/test_iterativos.py (20 en total).

## Fase 5: detalle

| Función                                           | Archivo      | Estado |
| ------------------------------------------------- | ------------ | ------ |
| f_cuaderno(x, y)                                  | newton2x2.py | Hecha  |
| jacobiano_cuaderno(x, y)                          | newton2x2.py | Hecha  |
| inversa_2x2(M)                                    | newton2x2.py | Hecha  |
| newton_2x2(F, J, x0, tolerancia, max_iteraciones) | newton2x2.py | Hecha  |

F y J son funciones de Python de (x, y). Devuelve el historial (k, x, error). 20 tests en tests/test_newton2x2.py.

## Fase 6: detalle

| Función                                   | Archivo       | Estado          |
| ----------------------------------------- | ------------- | --------------- |
| leer_numero(mensaje, por_defecto)         | utilidades.py | Hecha, 6 tests  |
| leer_entero(mensaje, minimo, por_defecto) | utilidades.py | Hecha, 4 tests  |
| imprimir_matriz(M, decimales)             | utilidades.py | Hecha, 7 tests  |
| main() y las cuatro opciones del menú     | main.py       | Hecha, 13 tests |

El programa se ejecuta con `.venv/bin/python main.py`.

## Ajustes tras probar el menú (2026-11-16)

- Tablas y matrices: el ancho de cada columna se calcula a partir del
  contenido, y los valores de 1e6 o más en valor absoluto van en notación
  científica. Antes, con una iteración divergente las columnas se pegaban.
  9 tests.
- leer_vector(n, mensaje, por_defecto): en el menú, Enter en x0 da el vector
  de ceros en Jacobi y Gauss-Seidel. En Newton no hay valor por defecto.
  4 tests.

## Cotejo con las diapositivas del profesor (2026-11-29)

Presentaciones: `FACTORIZACION_L_U_.pdf`, `JACOBI.pdf`, `GAUS-SEIDEL.pdf`,
`GAUS-SEIDEL_SOR.pdf` y `NEWTON-RAPHSON_2X2.pdf`.

- Confirmado: LU de Doolittle (unos en la diagonal de L), sin pivoteo, y
  dominancia diagonal estricta, suficiente pero no necesaria.
- Casos de clase como tests: 10 nuevos en lu, iterativos y newton2x2.
- Newton: seis sistemas en SISTEMAS (el del cuaderno y cinco ejercicios) y
  un submenú para elegirlos. 20 tests nuevos entre newton2x2, main y
  utilidades.
- LU: Doolittle se factoriza por eliminación, como en la diapositiva 7, y el
  vector intermedio se llama y. Crout sigue con fórmulas directas y es un
  extra: no está en el material del curso.
- El error del cero en la diagonal y el aviso de dominancia sugieren
  reordenar las ecuaciones. El programa no las reordena.

## Ejemplos de clase ejecutables (2026-11-29)

No hay sustentación: el profesor revisa el proyecto ejecutándolo, con
criterio abierto. El programa abre con un menú de dos entradas: ver los
casos de clase resueltos o resolver un sistema propio.

| Módulo          | Contenido                                                        |
| --------------- | ---------------------------------------------------------------- |
| ejemplos.py     | Catálogo de los 25 ejemplos de las diapositivas, y reordenar     |
| presentacion.py | Muestra cada ejemplo con su desarrollo paso a paso               |
| main.py         | main, menu_ejemplos y menu_resolver, que es el menú de la fase 6 |

- LU: cada operación de fila, las dos sustituciones y la comprobación
  A x = b. factorizar_lu anota los pasos en una lista opcional.
- Jacobi, Gauss-Seidel y SOR: cada iteración desarrollada, la tabla y la
  solución exacta por LU para comparar.
- Newton: F, J, determinante, inversa y punto nuevo en cada iteración.
- Un ejemplo que no converge (racks) se corta en las 10 primeras
  iteraciones.

Entrega: README.md, ejecutar.bat (Windows) y ejecutar.sh (macOS y Linux).
El programa solo necesita Python 3.6 o posterior, sin bibliotecas.
[VERIFICADO 2026-11-29 con el Python 3.9.6 de Apple]
ejecutar.bat está SIN PROBAR en Windows.

## Pruebas de aceptación y robustez (2026-11-29)

tests/test_aceptacion.py prueba los dos apartados del programa contra
referencias que no salen del propio código:

- Caja negra: ejecuta main.py con subprocess, recorre los 25 ejemplos y
  comprueba que teclear un ejemplo a mano da lo mismo que verlo resuelto.
- Oráculo: numpy.linalg.solve para los 18 sistemas lineales.
- Cada ecuación impresa en el desarrollo (565) se vuelve a calcular.
- Propiedades con semilla fija: 240 sistemas diagonal dominantes, 120
  matrices simétricas definidas positivas y Newton desde puntos desplazados.
- Entradas límite en "Resolver un sistema propio".

Arreglos que salieron de esas pruebas: Ctrl+C y el fin de entrada terminan
sin error; n va de 1 a 10 y las iteraciones de 1 a 1000; la tolerancia debe
ser mayor que cero; y una iteración con inf o nan se detiene.

Suite completa: 310 passed (29 de aceptacion, 48 de presentacion, 41 de lu, 36 de main, 37 de newton2x2, 27 de iterativos, 69 de utilidades, 21 de ejemplos y 2 de entorno) [VERIFICADO 2026-11-29].

## Próximo paso

Las seis fases y la etapa de ejemplos están hechas.
Falta probar ejecutar.bat en un Windows real.
Pregunta abierta para el profesor: la diapositiva 11 de Jacobi detiene con "menor o igual"
que la tolerancia, y el código usa "menor" estricto (ver docs/decisiones.md).

## Casos de prueba

- Newton 2x2 (cuaderno, 2026-11-02): x^2 + xy - 10 = 0 ; y + 3xy^2 - 57 = 0,
  desde (1,5 ; 3,5). F(x0) = (-2,5 ; 1,625). J = [[6,5 ; 1,5], [36,75 ; 32,5]],
  det = 156,125. Primera iteración: aprox. (2,036 ; 2,844). Solución: (2 ; 3).
  [VERIFICADO 2026-11-15 contra una guía universitaria con los mismos valores]
- La misma iteración sin redondear: (2,03603 ; 2,84388), error máximo 0,65612.
  Las iteraciones siguientes están en docs/casos-de-prueba.md.
- LU, Jacobi, Gauss-Seidel y SOR: sistema 3x3 de Chapra y Canale, en
  docs/casos-de-prueba.md. [VERIFICADO 2026-11-15]

## Criterios del cuaderno

- Parada: máximo de |x_i^k - x_i^(k-1)| menor que la tolerancia.
- Convergencia de Jacobi y Gauss-Seidel: dominancia diagonal estricta
  (suficiente, no necesaria).

## Agente AN

[VERIFICADO 2026-11-15] Patrón del agente Back: edita solo tests/, el código
principal va como diff para Ricardo. Hook deny-outside-tests.sh, 33 deny.
Probado en sesión real: Write y Edit fuera de tests/ bloqueados; Edit en
tests/ y pytest sin pedir permiso. Sin cubrir: escrituras desde Bash.

Flujo probado de punta a punta con utilidades.py: el agente propone los tests
(Fase 1) y se detiene; Ricardo da el OK; el agente escribe en tests/ y valida;
Ricardo escribe el método hasta que la suite pasa.

## Repos de referencia (consulta, sin clonar)

| Repositorio                          | Sirve para                               |
| ------------------------------------ | ---------------------------------------- |
| jcjimenezb123/MetodosNumericosPython | Los cuatro métodos en Python (cuadernos) |
| nickklos10/cot-4500-as4              | SOR y comprobación con NumPy             |
| Mostafa-sh/numerical-methods         | Los mismos métodos en MATLAB             |

## Cómo retomar en un chat nuevo

Adjuntar docs/estado.md, docs/decisiones.md y docs/casos-de-prueba.md.
El agente AN lee los dos primeros solo al iniciar.
