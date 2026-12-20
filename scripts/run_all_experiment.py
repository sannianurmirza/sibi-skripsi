"""
Master Script untuk menjalankan semua eksperimen skripsi secara otomatis.
Letakkan file ini di folder yang sama dengan train_bilstm_attention.py
Jalankan: python run_all_experiments.py
"""
import subprocess
import sys
import json
import pandas as pd
from pathlib import Path
import time

# ==========================================
# KONFIGURASI EKSPERIMEN
# ==========================================
BASE_DIR = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SCRIPT_TRAIN = BASE_DIR / "scripts" / "train_bilstm_attention.py"
RESULTS_DIR = BASE_DIR / "results"

# Definisikan semua skenario (run_name, argumen tambahan)
# Anda bisa mengomentari (memberi #) pada skenario yang tidak ingin dijalankan
# EXPERIMENTS = [
#     # 1. MODEL UTAMA (Untuk Tabel Utama Skripsi)
#     {"name": "01_main_model_lengkap", "args": []},
    
#     # 2. ABLATION STUDY: FITUR
#     {"name": "02_tanpa_bibir", "args": ["--variant", "hands_pose"]},
#     {"name": "03_hanya_tangan", "args": ["--variant", "hands"]},
#     # {"name": "04_tanpa_pose", "args": ["--variant", "hands_lips"]}, # Uncomment jika opsi ini ada di preprocess_features.py
    
#     # 3. ABLATION STUDY: ARSITEKTUR
#     {"name": "05_tanpa_attention", "args": ["--no-attention"]},
    
#     # 4. ABLATION STUDY: KOORDINAT Z
#     {"name": "06_tanpa_koordinat_z", "args": ["--no-z"]},
# ]

EXPERIMENTS = [
    # 1. Baseline Terbaik Anda (Untuk Pembanding)
    {"name": "T01_hands_baseline", "args": ["--variant  "hands"]},
    
    # 2. Model Lebih Kecil (Cegah Overfitting)
    {"name": "T02_hands_kecil", "args": ["--variant", "hands", "--hidden", "64", "--layers", "1"]},
    
    # 3. Model Lebih Besar (Tangkap Pola Kompleks)
    {"name": "T03_hands_besar", "args": ["--variant", "hands", "--hidden", "256", "--layers", "3", "--dropout", "0.4"]},
    
    # 4. Model dengan Class Weight (Abaikan Ketidakseimbangan)
    {"name": "T04_hands_classweight", "args": ["--variant", "hands", "--class-weight"]},

    # 5. Model dengan Deteksi Channel
    {"name": "T05_hands_det_channel", "args": ["--variant", "hands", "--det-channels"]},
    ]

# Pengaturan Training
EPOCHS = 100
SEED = 42

# ==========================================

def run_experiment(exp_name, extra_args):
    print(f"\n{'='*60}")
    print(f"🚀 MEMULAI EKSPERIMEN: {exp_name}")
    print(f"{'='*60}")
    
    cmd = [
        sys.executable, str(SCRIPT_TRAIN),
        "--epochs", str(EPOCHS),
        "--seed", str(SEED),
        "--run-name", exp_name
    ] + extra_args

    print(f"Perintah: {' '.join(cmd)}\n")
    
    start_time = time.time()
    try:
        # Jalankan dan tampilkan output langsung ke terminal
        subprocess.run(cmd, check=True)
        durasi = (time.time() - start_time) / 60
        print(f"\n✅ Selesai: {exp_name} (Durasi: {durasi:.1f} menit)")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ GAGAL: {exp_name}. Error: {e}")
        return False

def compile_results():
    print(f"\n{'='*60}")
    print("📊 MERANGKUM HASIL AKHIR (5-FOLD CROSS VALIDATION)")
    print(f"{'='*60}")
    
    summary_data = []
    
    for exp in EXPERIMENTS:
        exp_name = exp["name"]
        summary_path = RESULTS_DIR / exp_name / "summary.json"
        
        if not summary_path.exists():
            print(f"⚠️  File summary untuk '{exp_name}' tidak ditemukan. Dilewati.")
            continue
            
        with open(summary_path, "r") as f:
            data = json.load(f)
            
        # Ambil data subset "semua" (keseluruhan)
        all_data = data.get("semua", {})
        
        summary_data.append({
            "Eksperimen": exp_name,
            "Akurasi (Mean)": f"{all_data.get('acc_mean', 0)*100:.2f}%",
            "Akurasi (SD)": f"± {all_data.get('acc_sd', 0)*100:.2f}%",
            "Macro-F1 (Mean)": f"{all_data.get('f1_mean', 0)*100:.2f}%",
            "Macro-F1 (SD)": f"± {all_data.get('f1_sd', 0)*100:.2f}%"
        })
        
    if not summary_data:
        print("Belum ada hasil eksperimen yang bisa dirangkum.")
        return
        
    df = pd.DataFrame(summary_data)
    
    # Simpan ke CSV
    out_csv = RESULTS_DIR / "RANGKUMAN_SKRIPSI.csv"
    df.to_csv(out_csv, index=False)
    
    # Tampilkan di terminal dengan format rapi
    print("\nTabel Perbandingan Model:")
    print(df.to_string(index=False))
    print(f"\n💾 Tabel di atas juga disimpan di: {out_csv}")
    
    # Tambahkan perbandingan literatur
    print("\n--- Perbandingan dengan Penelitian Sebelumnya ---")
    print("Ho & Santoso (2025) : 68.17% (Macro-F1) / 68.17% (Akurasi)")
    print("Ho & Santoso (2026) : 81.17% (Akurasi)")
    print("Penelitian Anda     : Lihat tabel di atas ^")


if __name__ == "__main__":
    print("Mulai menjalankan rangkaian eksperimen untuk skripsi...")
    print(f"Total skenario: {len(EXPERIMENTS)}")
    print(f"Epochs per skenario: {EPOCHS}")
    
    gagal = []
    for exp in EXPERIMENTS:
        success = run_experiment(exp["name"], exp["args"])
        if not success:
            gagal.append(exp["name"])
            
    if gagal:
        print(f"\n⚠️ Ada eksperimen yang gagal: {gagal}")
        print("Silakan cek error di atas sebelum merangkum.")
    
    # Rangkum hasil akhir
    compile_results()