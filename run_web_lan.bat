@echo off
cd /d "%~dp0"

if not exist "deploy\nginx\bin\nginx.exe" (
    echo [SIBI LAN] Nginx belum terpasang. Menjalankan setup otomatis...
    powershell -ExecutionPolicy Bypass -File "deploy\nginx\setup_nginx_https.ps1"
    if errorlevel 1 (
        echo [GALAT] Setup Nginx gagal.
        pause
        exit /b 1
    )
)

echo [SIBI LAN] Memulai Nginx HTTPS Reverse Proxy (port 8443)...
pushd "deploy\nginx\bin"
nginx.exe -s stop >nul 2>&1
start "" /b nginx.exe
popd

for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } | Sort-Object { if ($_.InterfaceAlias -match 'Wi-Fi|Ethernet') { 0 } else { 1 } } | Select-Object -First 1 -ExpandProperty IPAddress)"`) do set LAN_IP=%%I

echo.
echo ====================================================================
echo   Web SIBI (4 Kategori) aktif di Wi-Fi/LAN!
echo   Buka di LAPTOP BARU : https://%LAN_IP%:8443
echo   Buka di PC ini      : https://localhost:8443  (atau http://127.0.0.1:8000)
echo   Tekan Ctrl+C untuk menghentikan FastAPI ^& Nginx.
echo ====================================================================
echo.

set SIBI_DEVICE=cpu
set GLOG_minloglevel=2
".venv\Scripts\python.exe" web\app.py

echo [SIBI LAN] Menghentikan Nginx...
pushd "deploy\nginx\bin"
nginx.exe -s quit >nul 2>&1
popd
