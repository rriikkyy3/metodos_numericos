#!/bin/sh
# Comprueba que haya Python 3 y abre el programa. No instala nada.
cd "$(dirname "$0")" || exit 1

echo "Este script comprueba que haya Python 3 y abre el programa (main.py)."
echo "No instala nada ni cambia la configuración del equipo."
echo

if command -v python3 >/dev/null 2>&1; then
    echo "Python encontrado: $(python3 --version)"
    echo
    exec python3 main.py
fi

echo "No se encontró python3 en este equipo."
echo "Se puede instalar desde https://www.python.org/downloads/"
exit 1
