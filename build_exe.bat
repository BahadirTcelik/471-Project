@echo off
REM Windows .exe uretir. Cift tiklayarak calistirilabilir. Cikti: release\EE471LoadFlow.exe
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version || (echo Python bulunamadi. python.org'dan 3.11+ kur, "Add to PATH" isaretle. & pause & exit /b 1)
if not exist .venv (%PY% -m venv .venv || (echo venv olusturulamadi & pause & exit /b 1))
call .venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt pyinstaller pytest || (echo pip install basarisiz & pause & exit /b 1)

python -m pytest -q || (echo Testler basarisiz, derleme yapilmadi. & pause & exit /b 1)

pyinstaller --noconfirm --clean --onefile --windowed ^
  --name EE471LoadFlow ^
  --add-data "cases/json;cases/json" ^
  --exclude-module tkinter --exclude-module matplotlib --exclude-module pkg_resources ^
  --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtWebEngineWidgets ^
  --exclude-module PySide6.QtQuick --exclude-module PySide6.QtQml --exclude-module PySide6.QtMultimedia ^
  main.py || (echo PyInstaller basarisiz & pause & exit /b 1)

if not exist release mkdir release
copy /Y dist\EE471LoadFlow.exe release\EE471LoadFlow.exe
echo.
echo Bitti: release\EE471LoadFlow.exe
pause
