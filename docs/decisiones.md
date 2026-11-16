# Decisiones

## 2026-11-15
- **Python por consola.** Por qué: sintaxis cercana a MATLAB (el software
  del curso), poco código, sin licencia. Descartados VBA de Excel
  (depuración lenta) y C# (más armazón, sin matrices nativas).
- **Algoritmos a mano; NumPy solo para arreglos y para comprobar.**
  Por qué: lo que se evalúa es el método.
- **Entorno virtual con el Python de Homebrew, por ruta completa.**
  Por qué: `python3` apunta al 3.9.6 de Apple, y el de Homebrew no deja
  instalar paquetes fuera de un entorno. No se toca el PATH.
- **Estado en docs/, dentro del repo.** Por qué: separado del Brain de
  IT Ops, versionado con el código y transferible a un chat nuevo.
- **Repos de referencia como consulta, no como base.** Por qué: son
  cuadernos pensados para explicar, y el código propio se puede sustentar.
- **Agente AN con el patrón de Back.** Por qué: quien escribe los
  métodos es Ricardo; el agente escribe tests y propone diffs.
