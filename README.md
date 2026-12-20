# Deteksi Kata SIBI — Web Perbandingan 2 Model Terbaik

Aplikasi web real-time (webcam) dan upload video untuk mendeteksi **29 kosakata SIBI** sekaligus membandingkan dua model terbaik berbasis **Multimodal BiLSTM + Temporal Attention** (*Hands + Upper Pose + Signer-Invariant Lips*, Ensemble 5-Fold):

| Model | Nama Run | Penanganan Video Pendek (`N < 30`) | Pooled Acc | Pooled Macro-F1 |
| :--- | :--- | :--- | :---: | :---: |
| **Model A** (`d01_dup`) | `D01_m11_dup_s2024` | Duplicate merata | **97.23%** | **97.24%** |
| **Model B** (`a00_pad`) | `A00_m11_reference_s7` | Zero post-padding | **96.78%** | **96.80%** |

Kedua bundle model (masing-masing 5 fold + statistik normalisasi Z-score, ~17 MB per file) sudah tersedia siap pakai di `web/artifacts/`, sehingga **tidak perlu membawa dataset mentah maupun file `features_*.npz`** saat pindah PC.

---

## Apakah Perlu CUDA di PC Baru?

- **Untuk menjalankan aplikasi web (Real-Time / Upload Video): TIDAK PERLU CUDA.**
  - Berdasarkan pengujian langsung, inferensi kedua model ensemble (total 10 fold, `batch_size=1`) justru **lebih cepat di CPU (~18 ms)** dibandingkan di GPU CUDA (~39 ms) karena model BiLSTM berukuran ringan sehingga *overhead* transfer CPU↔GPU tidak terbayar pada `batch_size=1`.
  - MediaPipe Holistic juga berjalan di CPU (~25–35 ms/frame → **~25–29 FPS**).
  - Instalasi PyTorch CPU jauh lebih kecil (~200 MB) dibanding CUDA (~2.5 GB) dan berjalan di laptop/PC mana saja.
- **CUDA hanya disarankan** jika di PC baru Anda berencana **melakukan training ulang** skrip di folder `scripts/`.
- Aplikasi otomatis memilih `cuda` bila tersedia atau `cpu` jika tidak ada GPU. Untuk memaksa CPU di PC yang punya GPU, set variabel `SIBI_DEVICE=cpu`.

---

## Prasyarat Penting di PC Baru

> **Wajib menggunakan Python 3.11** (mis. Python 3.11.9).
> Paket `mediapipe==0.10.21` (versi terakhir yang menyediakan API `mp.solutions.holistic` identik dengan training) **belum mendukung Python 3.13+**.

---

## Cara Instalasi & Menjalankan di PC Baru (Windows PowerShell)

### 1. Clone repository
```powershell
git clone <URL_REPO_GITHUB_ANDA>
cd <NAMA_FOLDER_REPO>
```

### 2. Buat virtual environment dengan Python 3.11
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```
*(Jika perintah `py` tidak ada, pastikan `python --version` menunjukkan `3.11.x`, lalu jalankan `python -m venv .venv`.)*

### 3. Install PyTorch (Pilih Salah Satu)

**Opsi A — CPU saja (Direkomendasikan untuk jalankan Web, cepat & ringan):**
```powershell
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cpu
```

**Opsi B — Dengan GPU NVIDIA CUDA (Opsional, bila punya GPU NVIDIA & butuh training ulang):**
```powershell
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126
```
*(Sesuaikan `cu126` / `cu124` / `cu121` dengan driver NVIDIA yang terpasang di PC baru — cek dengan perintah `nvidia-smi`.)*

### 4. Install dependensi web & MediaPipe
```powershell
.\.venv\Scripts\pip.exe install -r requirements-web.txt
```

### 5. Jalankan Web
Klik ganda **`run_web.bat`**, atau jalankan lewat PowerShell:
```powershell
.\.venv\Scripts\python.exe web\app.py
```
Lalu buka browser (Chrome / Edge) ke:
```
http://127.0.0.1:8000
```

*(Opsional, memaksa mode CPU agar latensi batch=1 paling rendah di PC ber-GPU:)*
```powershell
$env:SIBI_DEVICE="cpu"; .\.venv\Scripts\python.exe web\app.py
```

---

## Fitur Utama Web

- **Tab Kamera Real-Time**:
  - **Auto-Segment** (*default*): angkat tangan untuk memperagakan 1 kata, lalu diam/turunkan tangan ~0.5 detik → kedua model langsung dibandingkan.
  - **Sliding Window**: deteksi kontinu tanpa jeda dengan filter *hand-presence*, *confidence threshold*, dan *cooldown*.
  - Overlay skeleton langsung (tangan kiri/kanan, bahu/pose atas, bibir), grafik *Temporal Attention*, status **Sepakat / Berbeda**, susunan kalimat, dan tombol **Bacakan (Suara ID)**.
- **Tab Upload Video Uji**: uji video `.mp4`/`.avi`/`.mov`/`.webm` untuk melihat perbandingan prediksi kedua model dan kualitas deteksi landmark.
- **29 Kosakata SIBI**: `apa`, `beli`, `buah`, `dapat`, `guru`, `ibu`, `ikan`, `jadwal`, `jam`, `juara`, `kamu`, `kue`, `lahir`, `lihat`, `masak`, `nama`, `olahraga`, `pagi`, `pak`, `pasar`, `pulang`, `pulpen`, `punya`, `saudara`, `saya`, `sekarang`, `selamat`, `siang`, `tahun`.
