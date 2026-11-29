@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  Metodos numericos - proyecto de Analisis Numerico
echo ============================================================
echo.
echo Este archivo hace dos cosas:
echo   1. Comprueba que este equipo tenga Python 3.6 o posterior.
echo   2. Abre el programa, main.py, con ese Python.
echo No instala nada ni cambia la configuracion del equipo.
echo.

set "PY="
py -3 --version >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if not defined PY python --version >nul 2>&1
if not defined PY if not errorlevel 1 set "PY=python"
if defined PY %PY% -c "import sys; sys.exit(sys.version_info < (3, 6))" >nul 2>&1
if defined PY if errorlevel 1 set "PY="

if defined PY (
    echo Python encontrado:
    %PY% --version
    echo.
    %PY% main.py
) else (
    echo No se encontro Python 3.6 o posterior en este equipo.
    echo.
    echo Para instalarlo:
    echo   1. Abra https://www.python.org/downloads/ y descargue el instalador.
    echo   2. Al instalar, marque la casilla "Add python.exe to PATH".
    echo   3. Vuelva a abrir este archivo.
)

echo.
pause
