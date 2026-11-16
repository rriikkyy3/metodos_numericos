---
name: two-phase-work
description: Flujo en dos fases para todo método o arreglo. Fase 1 es análisis de solo lectura con referencias archivo:línea y termina deteniéndose; Fase 2 escribe solo en tests/. Usar cuando se pide analizar, cubrir o arreglar código de los métodos.
---

# Trabajo en dos fases

## Fase 1: análisis (solo lectura)
- Leer docs/estado.md y los archivos involucrados.
- Explicar qué hace el código hoy, con referencias archivo:línea.
- Proponer los tests, con el caso de clase del que sale cada valor esperado.
- Terminar deteniéndose: esperar el OK explícito de Ricardo.

## Fase 2: escritura (solo tests/)
- Escribir o ajustar archivos dentro de tests/.
- Correr la skill validate.
- Si hace falta cambiar un método, NO editarlo: entregar el cambio como
  bloque para aplicar a mano (ver "Formato de cambios" en CLAUDE.md).
