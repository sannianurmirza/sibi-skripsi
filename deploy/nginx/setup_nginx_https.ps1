<#
Setup Nginx Portabel + Sertifikat HTTPS (SAN) untuk akses Web SIBI dari laptop lain di Wi-Fi yang sama.
Tidak mengubah konfigurasi sistem Windows; seluruh biner & sertifikat disimpan di deploy/nginx/bin/.

Jalankan di PowerShell:
  powershell -ExecutionPolicy Bypass -File deploy\nginx\setup_nginx_https.ps1
#>
param(
    [string]$NginxVersion = "1.26.3",
    [string]$LanIp = ""
)

$ErrorActionPreference = "Stop"

$DeployDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$BinDir    = Join-Path $DeployDir "bin"
$NginxExe  = Join-Path $BinDir "nginx.exe"
$ConfSrc   = Join-Path $DeployDir "nginx.conf"

# 1. Deteksi IP Wi-Fi/LAN aktif
if (-not $LanIp) {
    $ipObj = Get-NetIPAddress -AddressFamily IPv4 |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.PrefixOrigin -ne "WellKnown"
        } |
        Sort-Object { if ($_.InterfaceAlias -match "Wi-Fi|Ethernet") { 0 } else { 1 } } |
        Select-Object -First 1
    if ($ipObj) {
        $LanIp = $ipObj.IPAddress
    } else {
        $LanIp = "127.0.0.1"
    }
}
Write-Host "[1/4] IP LAN/Wi-Fi terdeteksi: $LanIp" -ForegroundColor Cyan

# 2. Unduh Nginx portabel untuk Windows jika belum ada
if (-not (Test-Path $NginxExe)) {
    $zipUrl  = "https://nginx.org/download/nginx-$NginxVersion.zip"
    $zipPath = Join-Path $DeployDir "nginx-$NginxVersion.zip"
    $tmpDir  = Join-Path $DeployDir "_tmp_extract"
    Write-Host "[2/4] Mengunduh Nginx $NginxVersion untuk Windows..." -ForegroundColor Cyan
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $zipUrl -OutFile $zipPath -UseBasicParsing
    if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir }
    Expand-Archive -Path $zipPath -DestinationPath $tmpDir -Force
    if (Test-Path $BinDir) { Remove-Item -Recurse -Force $BinDir }
    Move-Item (Join-Path $tmpDir "nginx-$NginxVersion") $BinDir
    Remove-Item -Force $zipPath
    Remove-Item -Recurse -Force $tmpDir
    Write-Host "      Nginx terpasang di: $BinDir" -ForegroundColor Green
} else {
    Write-Host "[2/4] Nginx sudah tersedia di: $BinDir" -ForegroundColor Green
}

# 3. Buat sertifikat HTTPS (self-signed dengan SAN untuk IP LAN + localhost)
$CertsDir = Join-Path $BinDir "conf\certs"
New-Item -ItemType Directory -Force -Path $CertsDir | Out-Null

$openssl = $null
foreach ($cand in @(
    (Get-Command openssl -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "C:\Program Files\Git\usr\bin\openssl.exe",
    "C:\Program Files\Git\mingw64\bin\openssl.exe"
)) {
    if ($cand -and (Test-Path $cand)) { $openssl = $cand; break }
}
if (-not $openssl) {
    throw "openssl.exe tidak ditemukan (biasanya tersedia bersama Git for Windows)."
}

$extFile = Join-Path $CertsDir "san.cnf"
@"
[req]
default_bits       = 2048
prompt             = no
default_md         = sha256
distinguished_name = dn
x509_extensions    = v3_req

[dn]
CN = $LanIp

[v3_req]
subjectAltName = @alt_names

[alt_names]
IP.1 = $LanIp
IP.2 = 127.0.0.1
DNS.1 = localhost
"@ | Set-Content -Path $extFile -Encoding Ascii

$crtPath = Join-Path $CertsDir "server.crt"
$keyPath = Join-Path $CertsDir "server.key"

Write-Host "[3/4] Membuat sertifikat HTTPS (SAN: IP=$LanIp, 127.0.0.1, localhost)..." -ForegroundColor Cyan
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $openssl req -x509 -nodes -days 365 -newkey rsa:2048 `
    -keyout $keyPath -out $crtPath -config $extFile 2>&1 | Out-Null
$rcSsl = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($rcSsl -ne 0 -or -not (Test-Path $crtPath) -or -not (Test-Path $keyPath)) {
    throw "Gagal membuat sertifikat SSL (exit=$rcSsl)."
}
Write-Host "      Sertifikat tersimpan di: $CertsDir" -ForegroundColor Green

# 4. Pasang nginx.conf & uji sintaks dengan nginx -t
Copy-Item -Path $ConfSrc -Destination (Join-Path $BinDir "conf\nginx.conf") -Force
Write-Host "[4/4] Memvalidasi konfigurasi Nginx (nginx -t)..." -ForegroundColor Cyan
Push-Location $BinDir
try {
    $ErrorActionPreference = "Continue"
    & $NginxExe -t 2>&1 | ForEach-Object { Write-Host "      $_" }
    $rcNgx = $LASTEXITCODE
    $ErrorActionPreference = $prevEap
    if ($rcNgx -ne 0) { throw "Validasi nginx -t gagal (exit=$rcNgx)!" }
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "==================================================================" -ForegroundColor Green
Write-Host " SETUP NGINX HTTPS SELESAI!" -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Green
Write-Host "1) Jalankan server (Nginx + FastAPI) di PC ini:"
Write-Host "   .\run_web_lan.bat" -ForegroundColor Yellow
Write-Host ""
Write-Host "2) Buka di browser LAPTOP BARU (Wi-Fi yang sama):"
Write-Host "   https://${LanIp}:8443" -ForegroundColor Yellow
Write-Host "   (Saat muncul peringatan sertifikat lokal, klik 'Advanced' -> 'Proceed to ${LanIp}')"
Write-Host ""
Write-Host "3) Jika laptop baru belum bisa konek, buka port 8443 di Windows Firewall"
Write-Host "   (jalankan 1x di PowerShell 'Run as Administrator'):"
Write-Host "   New-NetFirewallRule -DisplayName 'SIBI Web HTTPS 8443' -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow" -ForegroundColor Cyan
Write-Host ""
Write-Host "Catatan: Jika IP Wi-Fi PC ini berubah suatu hari nanti, jalankan ulang script setup ini (~2 detik)."
