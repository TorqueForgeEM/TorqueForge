@echo off
rem Startet TorqueForge (Doppelklick): das TorqueForge-Fenster mit 3D-Modellansicht, Axial- und Transversalfluss.
rem Beim ersten Start installiert uv automatisch alle Abhaengigkeiten, auch die Gruppe "3d" (NGSolve, pyqtgraph, PyOpenGL).
cd /d "%~dp0"
uv run --group 3d python -m torqueforge3d.gui
if errorlevel 1 (
    echo.
    echo TorqueForge wurde mit einem Fehler beendet - siehe Meldung oben.
    pause
)
