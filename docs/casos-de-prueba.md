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

### Notas

- Las fuentes numeran la factorización como "ejemplo 10.1" del libro; la
  numeración puede variar entre ediciones.
- SOR (fase 4): con w = 1 debe dar las iteraciones de Gauss-Seidel de arriba.
  Pendiente: un valor calculado a mano con w distinto de 1.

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
