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
- **Tests primero.** El agente propone los tests y se detiene, Ricardo da
  el OK, el agente los escribe, y Ricardo escribe el método. Por qué: los
  valores esperados salen de ejercicios de clase y quedan fijados antes
  del código.
- **Dominancia diagonal estricta** (mayor, no mayor o igual). Por qué: es
  la fórmula general del cuaderno, y los tests la fijan. A confirmar con
  el profesor si acepta la igualdad; si la acepta, cambia un test y una
  comparación.
- **Las funciones de utilidades van en Python puro.** Por qué: devuelven
  `True`, `False` y números nativos, y se pueden explicar línea por línea.
- **Configuración del agente versionada, salvo settings.local.json.**
  Por qué: el repo es propio; en Back es local porque el repo es compartido.
- **Cómo se entregan los cambios.** Documentos cortos (docs/, CLAUDE.md):
  completos por heredoc. Código: `grep -n` antes de cada edición, y una
  edición por guardado. Por qué: Prettier formatea Markdown al guardar e
  inserta líneas; el 2026-11-15 dos ediciones por número de línea cayeron
  en la línea equivocada (arreglo en el commit 1bb9045).
- **Commits en inglés, `type(module): description`, un propósito por commit.**
- **Lectura por consola en tres funciones.** `convertir_fila` convierte y
  valida una línea, sin `input()` ni `print()`; `leer_vector` y `leer_matriz`
  solo piden líneas y reintentan. Por qué: casi todos los tests comparan un
  texto contra una lista, sin simular la consola.
- **Entrada con coma o punto decimal, valores separados por espacios; salida
  con punto.** Por qué: el cuaderno usa coma y los ejercicios se teclean tal
  cual; el punto es lo nativo de Python.
- **`nan` e `inf` se rechazan en la entrada.** Por qué: `float()` los acepta,
  y uno solo en la matriz arruina cualquier método sin avisar.
- **Historial de iteraciones: lista de tuplas `(k, x, error)`, con
  `error = None` en k = 0.** Por qué: es lo que recibe `imprimir_tabla` y lo
  que devolverán Jacobi, Gauss-Seidel y Newton.
- **Tabla con 6 decimales por defecto; los tests no fijan anchos de columna.**
  Por qué: es la precisión de docs/casos-de-prueba.md. Los tests comparan los
  valores de cada línea y exigen que todas midan lo mismo.
- **Esqueletos con `raise NotImplementedError` después de que el agente
  escribe los tests.** Por qué: los tests importan arriba del archivo, y sin
  las funciones no carga ninguno; con los esqueletos fallan uno por uno.
- **LU con dos variantes, Doolittle y Crout, sin pivoteo.** Se elige con
  `factorizar_lu(A, variante)`. Por qué: falta confirmar cuál usa el
  profesor, y así sirven las dos. El pivoteo queda fuera hasta ver su
  documento.
- **LU por fórmulas directas, no por eliminación con multiplicadores.**
  Por qué: la misma estructura sirve para las dos variantes. El resultado
  es el de Chapra: el multiplicador f21 es l21.
- **Cualquier pivote cero lanza `ValueError`, también el último, y se
  compara con `== 0`.** Por qué: la matriz es singular y sin pivoteo no hay
  cómo seguir. Una tolerancia obligaría a justificar un eps que depende de
  la escala. Un pivote pequeño pero no nulo pasa y pierde precisión.
- **Las sustituciones dividen siempre por la diagonal.** Por qué: así
  sirven para Doolittle y para Crout sin saber cuál es.
- **Desde las funciones de lectura, los métodos los entrega Claude por
  bloques; Ricardo los pega y corre la suite.** Decisión de Ricardo. Cambia
  quién escribe el método en "Agente AN con el patrón de Back" y en "Tests
  primero"; el resto de ese flujo sigue igual.
- **Jacobi y Gauss-Seidel devuelven el historial y no lanzan error si no
  convergen.** Por qué: el menú puede mostrar la tabla y avisar; quien llama
  compara el último error con la tolerancia.
- **La dominancia diagonal no se comprueba dentro de los métodos.** Por qué:
  es suficiente, no necesaria. La avisará el menú con `es_diagonal_dominante`.
- **Parada estricta: error menor que la tolerancia.** Por qué: es el
  criterio del cuaderno. Un test con el error igual a la tolerancia lo fija.
- **Un cero en la diagonal lanza `ValueError`.** Por qué: los dos métodos
  dividen por ella.
- **Cada fila del historial guarda una lista propia.** Por qué: si se
  guardara la misma lista, toda la tabla mostraría el último valor.
- **SOR es el parámetro `w` de `gauss_seidel`, con valor 1 por defecto.**
  Por qué: w = 1 es Gauss-Seidel, y los tests de la fase 3 siguen valiendo
  sin tocarlos.
- **Fórmula de SOR en la forma `(1 - w) * x_anterior + w * x_gs`.** Por qué:
  con w = 1 da exactamente el valor de Gauss-Seidel. La forma equivalente
  `x_anterior + w * (x_gs - x_anterior)` puede diferir en el último bit.
- **Un `w` fuera del intervalo abierto (0, 2) lanza `ValueError`.** Por qué:
  fuera de ese rango SOR no converge.
- **Newton recibe el sistema como funciones de Python, `F(x, y)` y
  `J(x, y)`.** Por qué: el método queda general y se prueba con otro
  sistema. Descartados el sistema fijo dentro del método (solo resuelve un
  ejercicio) y las ecuaciones tecleadas con `eval` (difíciles de sustentar
  línea por línea).
- **El sistema del cuaderno va en el módulo, como `f_cuaderno` y
  `jacobiano_cuaderno`.** Por qué: lo usan el menú y los tests.
- **Jacobiano analítico e inversa 2x2 por la fórmula del determinante.**
  Por qué: es el procedimiento del cuaderno. Un determinante cero lanza
  `ValueError`.
- **Menú con cuatro opciones: LU, Jacobi, Gauss-Seidel / SOR y Newton 2x2.**
  Newton usa el sistema del cuaderno. Por qué: el menú une lo que ya está
  probado y no contiene ningún cálculo.
- **Orden fijo de preguntas y cuatro textos fijos en la salida:**
  `Convergió`, `No convergió`, `diagonal dominante` y `Error:`. Por qué: los
  tests de punta a punta simulan lo que teclea el usuario y necesitan algo
  estable. El resto del texto del menú es libre.
- **Enter acepta los valores por defecto: tolerancia 1e-6, 100 iteraciones y
  w = 1.** Por qué: son los valores habituales y ahorran teclear.
- **Los `ValueError` de los métodos se muestran como `Error:` y se vuelve al
  menú.** Por qué: el programa no debe caerse por un pivote cero, un w
  inválido o un jacobiano singular.
- **Método de trabajo: los tests de cada módulo se escriben y se confirman
  antes que el código (test-first por módulo).** No es el ciclo corto
  rojo-verde-refactor de TDD: no hay paso de refactorización.

## 2026-11-16

- **Ancho de columna calculado a partir del contenido, en tablas y
  matrices.** Por qué: con el ancho fijo, un valor de 6 cifras enteras o más
  pegaba las columnas. Se vio al probar el menú con una matriz singular, que
  hace divergir a Jacobi.
- **Notación científica desde 1e6 en valor absoluto.** Por qué: una
  iteración divergente llega a números de decenas de cifras y la tabla no
  cabría en la pantalla.
- **Enter en x0 da el vector de ceros en Jacobi y Gauss-Seidel, pero no en
  Newton.** Por qué: es el punto de partida habitual; en Newton, (0, 0) hace
  singular el jacobiano del cuaderno.
- **Los avisos de entrada inválida muestran un ejemplo con la cantidad de
  números pedida.** Por qué: al probar el menú, el aviso sin ejemplo no
  bastó para saber cómo teclear una fila.

## 2026-11-29

- **Doolittle se factoriza por eliminación, como en la diapositiva 7 de LU.**
  Sustituye a "LU por fórmulas directas" en la variante Doolittle. Por qué:
  es el procedimiento que enseña el profesor (`f_q += lam * f_p` y
  `L[q][p] = -lam`) y se puede señalar en el código. Crout sigue con
  fórmulas directas; no está en el material del curso.
- **El vector intermedio de LU se llama `y`.** Por qué: es la notación de la
  diapositiva 8 (L y = b, U x = y). Antes era `d`, la de Chapra.
- **Dominancia diagonal estricta: confirmada.** Las diapositivas de Jacobi y
  de Gauss-Seidel usan "mayor que". Cierra el "a confirmar con el profesor".
- **La parada sigue siendo estricta (error menor que la tolerancia).** La
  diapositiva 11 de Jacobi escribe "menor o igual"; los ejercicios de SOR
  piden "una tolerancia de menor a". Solo cambia el resultado si el error es
  exactamente igual a la tolerancia. Queda como pregunta para el profesor.
- **Seis sistemas de Newton en `SISTEMAS`; Enter en x0 usa el punto inicial
  de la diapositiva.** Sustituye a "Enter en x0 no en Newton": ahora cada
  sistema trae su punto, salvo el de las balizas, que no lo tiene.
- **Los jacobianos se prueban contra diferencias finitas.** Por qué: están
  derivados a mano y es la comprobación que no depende de esa derivación.
- **El menú captura `ValueError` y `ArithmeticError`.** Por qué: una
  iteración divergente puede desbordar (`OverflowError`) y tumbaba el menú.
- **El programa no reordena las ecuaciones; lo sugiere.** Por qué: varios
  ejercicios de clase hay que reordenarlos para que sean dominantes, y esa
  decisión es parte del ejercicio.
- **Un valor que se redondea a cero se imprime sin signo.** Por qué: evita
  el `-0.000000` en las tablas.
- **No hay sustentación: el profesor ejecuta el programa, con criterio
  abierto.** Por eso el programa trae resueltos los ejemplos de clase y no
  hay que teclear nada para verlos.
- **Catálogo de 25 ejemplos en `ejemplos.py`, de las cinco presentaciones.**
  El menú principal tiene dos entradas, y el menú de la fase 6 queda como
  `menu_resolver`. Por qué: sus tests no cambian de respuestas ni de conteos.
- **Valores por defecto donde la diapositiva no los da.** x0 en ceros y
  tolerancia 1e-6; w = 1.2 en los ejemplos de SOR sin w; la errata
  "+ 52 = 5" se toma como 5 x3; balizas arranca en (1, 3).
- **Los ejemplos que no son dominantes se muestran tal como están y después
  reordenados.** Por qué: reordenar es parte del ejercicio.
- **Racks muestra que Gauss-Seidel no converge y da la solución por LU.** Las
  soluciones negativas o no enteras se muestran con una nota.
- **El desarrollo se muestra completo, con todas las iteraciones.** Decisión
  de Ricardo. Excepción: un ejemplo que no converge se corta en 10.
- **El desarrollo sale del mismo código que calcula.** `factorizar_lu` anota
  cada operación de fila en una lista opcional; en los iterativos y en
  Newton se reconstruye a partir del historial. Por qué: una segunda
  implementación solo para mostrar podría dar otra cosa.
- **El veredicto dice el error real, en notación científica.** Por qué: la
  tabla lo redondea a 6 decimales y parecía igual a la tolerancia.
- **Entrega por ejecución directa, sin contenedor.** Descartado Podman: el
  programa no tiene dependencias, y un contenedor cambiaría "tener Python"
  por "tener Podman". `ejecutar.bat` comprueba Python y abre el menú; no
  instala nada.
- **Corrección en la matriz de transistores.** Es
  `[[8, 2, 1], [2, 6, 1], [1, 2, 5]]`: se había leído por producto en vez de
  por material, y se detectó antes de llegar al repositorio.
- **Set de aceptación en `tests/test_aceptacion.py`.** Caja negra con
  subprocess, oráculo de NumPy, cada ecuación impresa vuelta a calcular,
  propiedades con semilla fija y entradas límite. Por qué: comprueba el
  programa real contra referencias que no salen del propio código.
- **SOR no se prueba con w mayor que 1 sobre matrices dominantes.** Por qué:
  ahí solo está garantizado para w entre 0 y 1; con w = 1.1 hubo un sistema
  2x2 dominante que tardó 2427 iteraciones. Con matrices simétricas
  definidas positivas sí se prueba con w de 0.3 a 1.9.
- **Ctrl+C y el fin de entrada terminan el programa sin error.** `main`
  captura `KeyboardInterrupt` y `EOFError` e imprime "Programa terminado.".
- **Límites en lo que se teclea: n de 1 a 10, iteraciones de 1 a 1000 y
  tolerancia mayor que cero.** Por qué: un máximo de iteraciones enorme
  colgaba el programa, y una tolerancia no positiva no se puede cumplir.
- **Un vector con inf o nan detiene la iteración y registra error infinito.**
  Por qué: `error_maximo` ignora los nan, y el programa llegaba a declarar
  convergencia con un nan en la solución. Lo encontró el agente al proponer
  los tests. No se tocó `error_maximo`; la regla está en los tres métodos.
- **El desarrollo usa dos decimales más que la tolerancia, con un mínimo de
  8.** Por qué: con 6 cifras, las últimas iteraciones imprimían líneas
  idénticas y las cuentas no cerraban a la vista. Se detectó al revisar la
  salida real del programa. La tabla de resumen sigue en 6 decimales.
- **En el desarrollo de Newton los puntos se llaman X0, X1, etc.** Por qué:
  en la tabla, x1 y x2 son las componentes, y el mismo nombre significaba
  dos cosas.
- **Publicado en https://github.com/rriikkyy3/metodos_numericos, público, en la cuenta personal de Ricardo.** Por
  qué: el profesor descarga el ZIP sin necesitar cuenta. Se publica todo,
  incluidos `docs/`, `CLAUDE.md` y `.claude/`. Antes de subir se reescribió
  el autor de los 55 commits del correo corporativo al personal; cambiaron
  los hashes y los dos que citaban los documentos se actualizaron.
