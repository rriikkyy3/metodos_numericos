---
name: validate
description: Valida un cambio con un comando que no modifica archivos (pytest desde el .venv). Usar antes de dar por terminado un cambio. Nunca pip install ni python -c.
---

# Validación sin tocar archivos

Desde la raíz del repo:

    .venv/bin/python -m pytest tests/ -q

Para un solo archivo: `.venv/bin/python -m pytest tests/test_lu.py -q`

## Reglas
- Reportar el código de salida y el resumen de pytest, no una opinión.
- Si un test falla, citar archivo, línea y el valor esperado contra el obtenido.
- No instalar paquetes. Si falta uno, decírselo a Ricardo.
- Un test que falla porque el método aún no existe es un resultado válido: reportarlo así.
