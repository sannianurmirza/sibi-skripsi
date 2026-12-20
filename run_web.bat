@echo off
cd /d "%~dp0"
echo Menjalankan Web Deteksi Kata SIBI di http://127.0.0.1:8000 ...
echo Tekan Ctrl+C untuk menghentikan server.
".venv\Scripts\python.exe" web\app.py
pause
