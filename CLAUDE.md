# CLAUDE.md — metodos_numericos

Proyecto de Análisis Numérico: consola en Python con Factorización LU,
Jacobi, Gauss-Seidel (con SOR) y Newton-Raphson para sistemas 2x2.

## Idioma

Responde siempre en español, sin importar el idioma del pedido o de la salida
de las herramientas. Términos técnicos en inglés cuando sea lo habitual.
Identificadores en español, sin tildes ni ñ.

## Autoridad de Claude Code — reglas duras

- Solo editas archivos dentro de tests/. Un hook bloquea todo lo demás.
- Los métodos (utilidades.py, lu.py, iterativos.py, newton2x2.py, main.py)
  los escribe Ricardo. Es un proyecto de aprendizaje: no entregues el
  algoritmo completo salvo que él lo pida de forma explícita.
- docs/ lo escribe solo Ricardo. Si el estado cambió, entrega el delta.
- Nunca push, pip, brew, curl ni intérpretes inline (python -c).
- Distingue siempre lo verificado de la hipótesis.

## Al iniciar una sesión

Leer docs/estado.md y docs/decisiones.md antes de responder.

## Comando canónico

    .venv/bin/python -m pytest tests/ -q

## Estructura

    main.py          menú de consola
    utilidades.py    lectura de matrices, tabla de iteraciones, criterio de parada
    lu.py            factorización LU y sustituciones
    iterativos.py    Jacobi y Gauss-Seidel (w opcional para SOR)
    newton2x2.py     Newton-Raphson para sistemas 2x2
    tests/           un test_<modulo>.py por módulo
    docs/            estado y decisiones

## Reglas de código

- Los algoritmos se programan a mano. NumPy solo para arreglos y para
  comprobar resultados (numpy.linalg.solve nunca dentro de un método).
- Criterio de parada del curso: máximo de |x_i^k - x_i^(k-1)| < tolerancia.
- Antes de Jacobi y Gauss-Seidel se verifica dominancia diagonal y se
  avisa si no se cumple (criterio suficiente, no necesario).

## Convenciones de tests

- Los valores esperados salen de ejercicios de clase o de un cálculo
  verificado. Citar el origen en el nombre del test o en docs/estado.md.
- Comparar flotantes con pytest.approx y tolerancia explícita.
- Un test por comportamiento. Sin red ni archivos fuera de tests/ y /tmp.

## Reglas de proceso

- Todo trabajo va en dos fases (skill two-phase-work).
- Antes de dar algo por terminado, skill validate.

## Formato de cambios para Ricardo

- Archivo existente: un bloque por edición con
  `code -g <ruta completa>:<línea>`, luego "ahí ves X" y
  "reemplaza por / pega arriba / borra". Varias ediciones en un archivo,
  de abajo hacia arriba.
- Archivo nuevo: heredoc `cat > ruta <<'EOF'` con verificación al final.
- Comandos con la etiqueta 🖥️ MAC LOCAL.

## Skills

- validate
- two-phase-work
