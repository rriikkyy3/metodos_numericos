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
```

Calculado a mano, sin fuente externa.

### Notas

- Las fuentes numeran la factorización como "ejemplo 10.1" del libro; la
  numeración puede variar entre ediciones.
- SOR (fase 4): con w = 1 debe dar las iteraciones de Gauss-Seidel de arriba.
  Pendiente: un valor calculado a mano con w distinto de 1.
