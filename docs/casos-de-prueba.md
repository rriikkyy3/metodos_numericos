# Casos de prueba

Última actualización: 2026-11-15 (UTC-5)

Los valores van con punto decimal, como en los tests.

## Sistema 3x3 de Chapra y Canale (fases 2, 3 y 4)

Sistema 3x3 clásico de Chapra y Canale, referencia [1] de la guía del curso.
[VERIFICADO 2026-11-15 contra varias fuentes web y recalculado a mano]

### Sistema

```text
A = [[3.0, -0.1, -0.2],
     [0.1,  7.0, -0.3],
     [0.3, -0.2, 10.0]]
b = [7.85, -19.3, 71.4]
```

Solución exacta: x = [3.0, -2.5, 7.0]

### Factorización LU (Doolittle, sin pivoteo)

```text
L = [[1.0,         0.0,         0.0],
     [0.03333333,  1.0,         0.0],
     [0.1,        -0.02712994,  1.0]]
U = [[3.0, -0.1,        -0.2],
     [0.0,  7.00333333, -0.29333333],
     [0.0,  0.0,        10.01204188]]
```

- Sustitución hacia adelante (L d = b): d = [7.85, -19.56166667, 70.08429319]
- Sustitución hacia atrás (U x = d): da la solución exacta.
- Multiplicadores: f21 = 0.1/3 = 0.0333333 ; f31 = 0.3/3 = 0.1 ;
  f32 = -0.19/7.00333 = -0.0271300
- OJO: ese f32 es el del libro, con el divisor redondeado a 7.00333. Con
  todos los decimales es -0.02712994, el valor de L. En los tests va el de L.

### Factorización LU (Crout, sin pivoteo)

```text
L = [[3.0,  0.0,         0.0],
     [0.1,  7.00333333,  0.0],
     [0.3, -0.19,       10.01204188]]
U = [[1.0, -0.03333333, -0.06666667],
     [0.0,  1.0,        -0.04188482],
     [0.0,  0.0,         1.0]]
```

- Sustitución hacia adelante (L d = b): d = [2.61666667, -2.79319372, 7.0]
- Sustitución hacia atrás (U x = d): da la solución exacta.
- Calculado con un script y recalculado a mano por el agente, sin fuente
  externa. [VERIFICADO 2026-11-15: lu.py lo reproduce con tolerancia 1e-8]

### Dominancia diagonal

Cumple en sentido estricto: 3 > 0.3 ; 7 > 0.4 ; 10 > 0.5.
Por eso sirve también para Jacobi, Gauss-Seidel y SOR.

### Gauss-Seidel desde (0, 0, 0)

```text
Iteración 1 = [2.616667, -2.794524, 7.005610]
Iteración 2 = [2.990557, -2.499625, 7.000291]
```

### Jacobi desde (0, 0, 0)

```text
Iteración 1 = [2.616667, -2.757143, 7.140000]
Iteración 2 = [3.000762, -2.488524, 7.006357]
```

Calculado a mano, sin fuente externa.

### Errores y parada con tolerancia 1e-6, desde (0, 0, 0)

```text
Gauss-Seidel: error 7.005610 en k = 1 y 0.373890 en k = 2
              se detiene en k = 5 (error 3.5e-7)
Jacobi:       error 7.140000 en k = 1 y 0.384095 en k = 2
              se detiene en k = 7 (error 8.7e-8; en k = 6 es 1.27e-6)
```

Calculado con un script y recalculado a mano por el agente, sin fuente
externa. [VERIFICADO 2026-11-15: iterativos.py lo reproduce]

### SOR desde (0, 0, 0)

```text
w = 1.2
Iteración 1 = [3.140000, -3.362400, 8.374262], error 8.374262
Iteración 2 = [3.047445, -2.257657, 6.729256], error 1.645007
Con tolerancia 1e-6 se detiene en k = 12
(error 2.310e-6 en k = 11 y 4.952e-7 en k = 12)

w = 0.5
Iteración 1 = [1.308333, -1.387917, 3.536496], error 3.536496
```

Calculado con un script, sin fuente externa. El agente recalculó a mano las
iteraciones; la parada en k = 12 sale solo del script.
[VERIFICADO 2026-11-15: iterativos.py lo reproduce]

Con w = 1.2 tarda más que Gauss-Seidel (12 iteraciones contra 5): la matriz
es muy dominante y w = 1 ya está cerca del óptimo.

### Notas

- Las fuentes numeran la factorización como "ejemplo 10.1" del libro; la
  numeración puede variar entre ediciones.
- SOR (fase 4): con w = 1 da exactamente las iteraciones de Gauss-Seidel de
  arriba. Los valores con w distinto de 1 están en la sección de SOR.

## Casos pequeños de LU (fase 2)

Calculados a mano, sin fuente externa. Todos los valores son exactos.

```text
A = [[4, 3], [6, 3]]
Doolittle: L = [[1, 0], [1.5, 1]],  U = [[4, 3], [0, -1.5]]
Crout:     L = [[4, 0], [6, -1.5]], U = [[1, 0.75], [0, 1]]
```

Matrices con pivote cero, que deben dar ValueError en las dos variantes:

```text
Primer pivote:  [[0, 1], [1, 1]]
Segundo pivote: [[1, 1, 1], [1, 1, 2], [1, 2, 3]]
Último pivote:  [[1, 1], [1, 1]]
```

## Newton-Raphson 2x2 (fase 5)

### Sistema del cuaderno, desde (1.5, 3.5)

```text
f1 = x^2 + x*y - 10 ; f2 = y + 3*x*y^2 - 57
Solución: (2, 3)

F(x0) = [-2.5, 1.625]
J(x0) = [[6.5, 1.5], [36.75, 32.5]], determinante 156.125
Inversa de J(x0) = [[0.20816653, -0.00960769], [-0.23538831, 0.04163331]]

k = 1: [2.03602882, 2.84387510], error 0.65612490
k = 2: [1.99870061, 3.00228856], error 0.15841346
k = 3: [1.99999998, 2.99999941], error 0.00228915
k = 4: error 5.87e-7. Con tolerancia 1e-6 se detiene aquí.

Desde (0, 0) el jacobiano tiene determinante cero: ValueError.
```

Los valores en x0 y k = 1 son los del cuaderno (docs/estado.md). El agente
recalculó a mano k = 2; k = 3 y k = 4 salen de un script, sin fuente externa.
[VERIFICADO 2026-11-15: newton2x2.py lo reproduce]

### Circunferencia y recta, desde (1, 1)

```text
f1 = x^2 + y^2 - 5 ; f2 = x - y + 1
J = [[2x, 2y], [1, -1]]
Soluciones: (1, 2) y (-2, -1). Desde (1, 1) converge a (1, 2).

k = 1: [1.25, 2.25], error 1.25 (exacto)
k = 2: [57/56, 113/56], error 13/56
Con tolerancia 1e-6 se detiene en k = 5.
```

Propuesto y calculado a mano por el agente, sin fuente externa. Fija que el
método no depende del sistema del cuaderno y, con tolerancia 1.25, que la
parada es estricta. [VERIFICADO 2026-11-15: newton2x2.py lo reproduce]

## Casos de las diapositivas del profesor (2026-11-29)

Los valores marcados "de la diapositiva" están escritos en el material. Los
demás son enunciados de clase resueltos con el código; en LU el test
comprueba además que A x = b. [VERIFICADO 2026-11-29: 174 passed]

### Factorización LU (`FACTORIZACION_L_U_.pdf`)

```text
Diapositiva 7 (de la diapositiva):
A = [[-2, 4, -1], [4, -5, 4], [-6, -3, -14]]
L = [[1, 0, 0], [-2, 1, 0], [3, -5, 1]]
U = [[-2, 4, -1], [0, 3, 2], [0, 0, -1]]

Diapositivas 8 a 10 (de la diapositiva):
A = [[2, -3, 1], [-4, 9, 2], [6, -12, -2]], b = [3, 4, -2]
L = [[1, 0, 0], [-2, 1, 0], [3, -1, 1]]
U = [[2, -3, 1], [0, 3, 4], [0, 0, -1]]
y = [3, 10, -1], x = [4, 2, 1]

Diapositiva 13 (resueltos con el código):
A = [[-3, 2, 1], [-6, 7, 0], [6, -7, -1]], b = [-8, -3, 5] -> x = [4, 3, -2]
A = [[3, -1, 3], [-6, 6, -7], [9, 13, 3]], b = [1, -3, 5]  -> x = [3, -1, -3]

Diapositiva 3, semillero de robótica (resuelto con el código):
A = [[9, 14, 38], [1, 1, 1], [15, 200, 50]], b = [410, 25, 2030]
x = [12, 8, 5] (sensores, servomotores, placas)
```

### SOR (`GAUS-SEIDEL_SOR.pdf`, diapositiva 7)

```text
A = [[4, 3, 0], [3, 4, -1], [0, -1, 4]], b = [24, 30, -24]
x0 = (1, 1, 1), w = 1.25
k = 1: [6.3125000, 3.5195312, -6.6501465]
k = 2: [2.6223145, 3.9585266, -4.6004238]
k = 3: [3.1333027, 4.0102646, -5.0966863]
Con tolerancia 1e-7: 15 iteraciones hasta (3, 4, -5). Con w = 1, 32.

A = [[4, 1, -1], [-1, 3, 1], [2, 2, 5]], b = [12, -8, 14]
x0 = (1, 1, 1), w = 1.2, tolerancia 0.02
k = 1: [3.4, -2.44, 2.6992]
Se detiene en k = 7 (error 0.0248 en k = 6 y 0.0071 en k = 7), cerca de
(4, -2, 2).
```

El primer sistema no es estrictamente dominante (en la fila 2, 4 = 3 + 1) y
converge: sirve de ejemplo de "suficiente pero no necesaria". Es también el
caso en que SOR acelera frente a Gauss-Seidel.

### Jacobi (`JACOBI.pdf`, diapositiva 13)

```text
Tal como está escrito: cero en la diagonal, ValueError.
A = [[6, -2, 1], [1, 0, 4], [-2, 5, 0]], b = [4.6, 14.5, 8.7]

Con las filas 2 y 3 intercambiadas: dominante.
A = [[6, -2, 1], [-2, 5, 0], [1, 0, 4]], b = [4.6, 8.7, 14.5]
Desde (0, 0, 0), tolerancia 1e-6: converge a (0.9, 2.1, 3.4) en 17
iteraciones.
```

### Newton-Raphson 2x2 (`NEWTON-RAPHSON_2X2.pdf`)

```text
Diapositivas 6 y 7 (de la diapositiva), sistema del cuaderno:
x1 = (2.036, 2.8439), x2 = (1.999, 3.0022)
F(x1) = (-0.0645, -4.7560)
J(x1) = [[6.9159, 2.036], [24.2633, 35.7410]]
La diapositiva redondea x1 a 4 decimales antes de seguir; el código da
x2 = (1.99870061, 3.00228856).

Diapositivas 10 y 11 (resueltos con el código), tolerancia 1e-6:
1. x^2 + y^3 = 5 ; x sen(x) - y cos(x) - 1 = 0, x0 = (1, 1)
   k = 1: [1.47964375, 1.68023750] -> (1.35169755, 1.46944304) en k = 5
2. ln(xy) + x^2 y^2 = 8 ; x^2 - y^3 = 9, x0 = (2, 2)
   k = 1: [2.38585026, 1.04528342] -> (3.10220960, 0.85439677) en k = 5
3. x^2 + y^2 = 4 ; e^x - y = 1, x0 = (1, 1)
   k = 1: [1.07576569, 1.92423431] -> (1.00416874, 1.72963729) en k = 5
4. 2 cos(x) - raiz(2) cos(y) = 1 ; 2 sen(x) - raiz(2) sen(y) = -1,
   x0 = (pi/9, pi/6)
   k = 1: [-0.19622216, 0.48451085] -> (0, pi/4) en k = 5
5. x^2 + y^2 = 3.6^2 ; (x - 5)^2 + (y - 2)^2 = 4.1^2, sin x0 en la diapositiva
   Desde (1, 3):  (1.15051876, 3.41120310) en k = 4
   Desde (3, -2): (3.18568814, -1.67672034) en k = 4
```

Los jacobianos están derivados a mano y los tests los comparan con
diferencias finitas centradas.

### Enunciados con solución negativa

Resueltos con LU; no son errores del código.

```text
Muebles (FACTORIZACION_L_U_.pdf, diapositivas 11 y 12):
A = [[5, 2, 4], [3, 2, 4], [2, 1, 3]], b = [300, 240, 180]
x = (30, -15, 45): salen -15 sillas.

Racks (GAUS-SEIDEL.pdf, diapositivas 13 y 14):
A = [[8, 5, 6], [16, 8, 12], [20, 80, 40]], b = [620, 960, 3500]
x = (215, 140, -300). No es dominante en ningún orden y Gauss-Seidel no
converge.
```

## Catálogo de ejemplos (2026-11-29)

Resultado de cada ejemplo de `ejemplos.py`, tal como lo fijan los tests.
Donde la diapositiva no da parámetros se usan x0 = 0 y tolerancia 1e-6.
[VERIFICADO 2026-11-29: 261 passed]

```text
LU
  1 Semillero:           x = (12, 8, 5)
  2 Diapositiva 7:       solo factoriza
  3 Diapositivas 8 a 10: x = (4, 2, 1)
  4 Muebles:             x = (30, -15, 45)
  5 Diapositiva 13:      x = (4, 3, -2)
  6 Diapositiva 13:      x = (3, -1, -3)

Jacobi
  1 filas 1, 3, 2: k = 17, (0.9, 2.1, 3.4)
  2                k = 18, (-1, 3, 5)
  3 filas 3, 1, 2: k = 31, (1, -2, -1)

Gauss-Seidel
  1 Racks:         no converge; por LU, (215, 140, -300)
  2 Transistores:  k = 9, (99.8039216, 37.2058824, 87.1568627)
  3 filas 3, 2, 1: k = 8, (1, 4, 3)
  4                k = 10, (-0.0209281, -0.0318471, -0.2693358)

SOR
  1 filas 3, 2, 1, w = 1.2:    k = 11, (1, 4, 3)
  2 w = 1.25, tolerancia 1e-7: k = 15, (3, 4, -5)
  3 w = 1.2:                   k = 25, (-1, 3, 5)
  4 w = 1.2, tolerancia 0.02:  k = 7, cerca de (4, -2, 2)
  5 w = 1.2, tolerancia 0.01:  k = 5, cerca de (1.6428571, -2, 1.0714286)
  6 Transistores, w = 1.2:     k = 14

Newton, en el orden de SISTEMAS: k = 4, 5, 5, 5, 5, 4
```

Transistores (`GAUS-SEIDEL.pdf`, diapositiva 15, y `GAUS-SEIDEL_SOR.pdf`,
diapositiva 8). Las ecuaciones van por material, no por producto:

```text
A = [[8, 2, 1], [2, 6, 1], [1, 2, 5]], b = [960, 510, 610]
cobre: 8x + 2y + z = 960 ; zinc: 2x + 6y + z = 510 ; vidrio: x + 2y + 5z = 610
```
