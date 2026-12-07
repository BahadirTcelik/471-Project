@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist .venv\installed.ok (
  %PY% --version || (echo Python bulunamadi. python.org'dan 3.11+ kur, "Add to PATH" isaretle. & pause & exit /b 1)
  if not exist .venv (%PY% -m venv .venv || (echo venv olusturulamadi & pause & exit /b 1))
  .venv\Scripts\python -m pip install -q -r requirements.txt || (echo pip install basarisiz & pause & exit /b 1)
  echo ok> .venv\installed.ok
)
.venv\Scripts\python main.py
if errorlevel 1 (echo. & echo Uygulama hata verdi, yukaridaki mesaji oku. & pause)
