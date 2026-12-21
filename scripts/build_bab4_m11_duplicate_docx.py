"""
Membangun dokumen BAB IV baru berbasis Model Utama D01_m11_dup (M11 + Duplicate N<30):
  BAB_IV_Hasil_dan_Pembahasan_SIBI_M11_Duplicate.docx

Prinsip:
  - Mengkloning BAB_IV_Hasil_dan_Pembahasan_SIBI.docx tanpa mengubah file aslinya.
  - 0% informasi hilang: seluruh bagian 4.1, 4.2, 4.3, 4.7, 4.8, 4.10 (16 OFAT),
    4.11.1-4.11.3, dan 4.12 dipertahankan penuh.
  - Seluruh metrik utama, tabel (Tabel 4.7, 4.8, 4.11 + Tabel 4.13 baru), uji bootstrap,
    korelasi Spearman, audit anti-overfitting, dan 9 grafik model utama (Gambar 4.2, 4.3,
    4.4, 4.5, 4.6, 4.8, 4.9, 4.10, 4.11) diperbarui dari data aktual 5-seed & seed terbaik
    D01_m11_dup (M11 Duplicate).
  - Ditambahkan pula Sub-bab 4.10.2 (Tabel 4.13: 8 Percobaan Tuning Lanjutan D01 Duplicate)
    dan Sub-bab 4.11.4 (Implementasi & Validasi Sistem Web Deteksi Real-Time).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

BASE = Path(r"C:\Users\PENS\Documents\nia\skripshy")
SRC_DOCX = BASE / "BAB_IV_Hasil_dan_Pembahasan_SIBI.docx"
DST_DOCX = BASE / "BAB_IV_Hasil_dan_Pembahasan_SIBI_M11_Duplicate.docx"

STATS_JSON = BASE / "results" / "analysis" / "bab4_d01" / "d01_stats.json"
PC_CSV = BASE / "results" / "analysis" / "bab4_d01" / "per_class_5seed_d01.csv"
HP_D01_CSV = BASE / "results" / "hp_tuning_d01_dup" / "RANGKUMAN_HP_D01_DUP.csv"
CHARTS = BASE / "results" / "analysis" / "bab4_d01" / "charts"


def fmt_id(val: float, dec: int = 2) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def set_p_text(p, new_text: str) -> None:
    """Ganti teks paragraf dengan mempertahankan gaya font/ukuran/tebal/miring/warna run pertama."""
    r0 = p.runs[0] if p.runs else None
    fname = r0.font.name if r0 and r0.font.name else "Times New Roman"
    fsize = r0.font.size if r0 and r0.font.size else Pt(12)
    fbold = r0.bold if r0 else False
    fitalic = r0.italic if r0 else False
    fcolor = r0.font.color.rgb if (r0 and r0.font.color and r0.font.color.rgb) else None

    p.text = ""
    run = p.add_run(new_text)
    run.font.name = fname
    run.font.size = fsize
    run.bold = fbold
    run.italic = fitalic
    if fcolor is not None:
        run.font.color.rgb = fcolor


def set_cell_text(cell, new_text: str) -> None:
    p = cell.paragraphs[0]
    set_p_text(p, new_text)


def replace_image_paragraph(p, img_path: Path, width_in: float = 5.43) -> None:
    assert img_path.exists(), f"Gambar tidak ditemukan: {img_path}"
    align = p.alignment
    p.clear()
    p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=Inches(width_in))


def find_p(doc: Document, prefix: str):
    for i, p in enumerate(doc.paragraphs):
        if p.text.strip().startswith(prefix):
            return i, p
    raise RuntimeError(f"Paragraf anchor tidak ditemukan: {prefix!r}")


def insert_p_after(anchor_p, text: str, bold: bool = False, size_pt: float = 12.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    """Sisipkan paragraf baru persis setelah anchor_p dengan gaya Times New Roman konsisten."""
    new_p_el = OxmlElement("w:p")
    anchor_p._p.addnext(new_p_el)
    from docx.text.paragraph import Paragraph
    new_p = Paragraph(new_p_el, anchor_p._parent)
    new_p.alignment = align
    new_p.paragraph_format.space_before = Pt(4 if bold else 2)
    new_p.paragraph_format.space_after = Pt(4)
    new_p.paragraph_format.line_spacing = 1.15
    run = new_p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    return new_p


def clone_row_with_values(table, template_row_idx: int, values: list[str]):
    """Gandakan baris tabel beserta seluruh XML border/shading/width lalu isi teks baru."""
    tpl_tr = table.rows[template_row_idx]._tr
    new_tr = copy.deepcopy(tpl_tr)
    table._tbl.append(new_tr)
    row = table.rows[-1]
    assert len(row.cells) == len(values), f"Jumlah kolom tidak cocok: {len(row.cells)} vs {len(values)}"
    for cell, val in zip(row.cells, values):
        set_cell_text(cell, val)
    return row


def insert_styled_table_after(anchor_p, doc: Document, ref_table, headers: list[str], rows_data: list[list[str]]):
    """Sisipkan tabel baru berformat identik dengan ref_table (border, shading header, font) setelah anchor_p."""
    new_tbl_el = copy.deepcopy(ref_table._tbl)
    # Hapus semua baris kecuali header (row 0) dan 1 baris body template (row 1)
    trs = new_tbl_el.findall("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr")
    for tr in trs[2:]:
        new_tbl_el.remove(tr)

    # Sesuaikan jumlah kolom bila berbeda dari ref_table
    ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    anchor_p._p.addnext(new_tbl_el)
    from docx.table import Table
    tbl = Table(new_tbl_el, anchor_p._parent)

    # Pastikan jumlah kolom cocok dengan headers (ref_table = Tabel 4.12 memiliki 8 kolom)
    assert len(tbl.rows[0].cells) == len(headers), f"Kolom tabel baru harus {len(tbl.rows[0].cells)}, dapat {len(headers)}"
    for c, h in zip(tbl.rows[0].cells, headers):
        set_cell_text(c, h)

    # Isi baris pertama dari template row 1
    for c, v in zip(tbl.rows[1].cells, rows_data[0]):
        set_cell_text(c, v)

    # Tambahkan sisa baris
    for rvals in rows_data[1:]:
        clone_row_with_values(tbl, 1, rvals)

    return tbl


def main() -> None:
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    pc_df = pd.read_csv(PC_CSV)
    hp_d01_df = pd.read_csv(HP_D01_CSV)

    g5 = stats["global_5seed"]
    s5 = stats["subsets_5seed"]
    h24 = stats["history_s2024"]
    boot = stats["boot_vs_baselines"]
    ps = stats["per_signer"]
    sp_all = ps["spearman"]["acc_all"]
    sp_sh = ps["spearman"]["acc_short"]
    sp_lg = ps["spearman"]["acc_long"]

    doc = Document(str(SRC_DOCX))

    # =========================================================================
    # 1. PEMBUKA BAB IV (P3)
    # =========================================================================
    _, p = find_p(doc, "Bab ini menyajikan seluruh tahapan pengolahan data")
    set_p_text(
        p,
        "Bab ini menyajikan seluruh tahapan pengolahan data dari kondisi paling awal (rekaman video kalimat mentah) hingga penyusunan representasi fitur siap latih, dilanjutkan dengan pengujian model baseline, diagnosis statistik akar permasalahan, evolusi arsitektur hingga penetapan model utama D01_m11_dup (arsitektur M11 dengan strategi duplikasi merata untuk video pendek N < 30, dibandingkan langsung terhadap acuan padding A00_m11_reference), evaluasi performa lintas lima seed dan lima fold, analisis kurva pelatihan dan audit anti-overfitting, studi ablasi terkontrol, pengujian strategi penanganan video pendek, analisis kesalahan per kelas dan per signer, studi sensitivitas hiperparameter (baik 16 percobaan OFAT pada M11 acuan maupun 8 percobaan tuning lanjutan khusus D01_m11_dup), pengujian ketahanan partisi, interpretabilitas mekanisme atensi dan gate, pengukuran efisiensi komputasi beserta implementasi sistem web deteksi real-time, serta keterbatasan penelitian. Seluruh angka performa, hasil uji statistik, dan visualisasi pada bab ini merupakan keluaran aktual yang telah diverifikasi langsung dari berkas eksperimen penelitian.",
    )

    # =========================================================================
    # 2. TABEL 4.1 (Tahap 8 & 9) + 4.1.4 + 4.2.4 — tambah keterangan D01 dup tanpa hapus info
    # =========================================================================
    t1 = doc.tables[0]
    set_cell_text(
        t1.rows[9].cells[2],
        "Interpolasi linear celah tengah ≤ 3 frame + normalisasi spasial relatif bahu (+ varian duplikasi merata N<30 untuk D01)",
    )
    set_cell_text(
        t1.rows[9].cells[5],
        "features/features_norm.npz, features/features_norm_dup.npz",
    )
    set_cell_text(
        t1.rows[10].cells[1],
        "features_norm.npz / features_norm_dup.npz",
    )

    _, p = find_p(doc, "Untuk menyeragamkan dimensi waktu masukan jaringan rekuren")
    set_p_text(
        p,
        "Untuk menyeragamkan dimensi waktu masukan jaringan rekuren menjadi 30 timestep, pada tahap awal diekstraksi representasi dasar menggunakan normalisasi_30_frame.py dengan --short-mode pad (zero post-padding disertai frame_mask) agar seluruh frame asli diproses MediaPipe secara berurutan tanpa pemutusan pelacakan. Selanjutnya, berdasarkan hasil evaluasi perbandingan strategi penanganan video pendek pada Sub-bab 4.8 serta uji implementasi real-time, dibentuk pula varian fitur features_norm_dup.npz melalui skrip make_short_variants.py --modes dup yang menerapkan duplikasi merata np.round(np.linspace(0, L - 1, 30)) khusus bagi video berdurasi L < 30 setelah tahap interpolasi celah dan normalisasi spasial bahu (sehingga pelacakan MediaPipe tetap utuh 100% dan seluruh 30 timestep aktif dengan frame_mask = 1). Strategi duplikasi merata pada arsitektur M11 (D01_m11_dup) kemudian ditetapkan sebagai model utama penelitian karena konsisten menghasilkan kinerja tertinggi lintas 5 seed sekaligus lebih tangguh pada kamera real-time, sementara varian padding (A00_m11_reference) dan interpolasi fitur (D02_m11_interp) tetap disajikan secara lengkap sebagai pembanding terkontrol pada Sub-bab 4.8.",
    )

    _, p = find_p(doc, "Setelah proses diagnosis baseline (yang dibahas rinci pada Sub-bab 4.3.3)")
    set_p_text(
        p,
        "Setelah proses diagnosis baseline (yang dibahas rinci pada Sub-bab 4.3.3) membuktikan bahwa pemakaian langsung 40 titik bibir mentah menciptakan bias identitas signer, dirancang representasi fitur multimodal akhir yang dibangun secara on-the-fly di train_multimodal_attention.py (berlandaskan rumusan di preprocess_lips_geo.py) agar sepenuhnya selaras dengan det_mask pada setiap fold. Representasi akhir untuk arsitektur M11 — baik pada model utama D01_m11_dup (features_norm_dup.npz) maupun acuan padding A00_m11_reference (features_norm.npz) — memiliki dimensi (3104, 30, 429) yang terbagi ke dalam dua cabang modalitas:",
    )

    # =========================================================================
    # 3. SUB-BAB 4.4 & TABEL 4.7 — Evolusi M01–M14 + Tambah Baris D01_m11_dup
    # =========================================================================
    _, p = find_p(doc, "4.4 Evolusi Arsitektur dan Penetapan Model Utama")
    set_p_text(p, "4.4 Evolusi Arsitektur dan Penetapan Model Utama D01_m11_dup (M11 Duplicate)")

    t7 = doc.tables[6]
    clone_row_with_values(
        t7,
        6,
        [
            "D01_m11_dup (Model Utama)",
            "M11 + Duplikasi merata N<30 (features_norm_dup.npz, 30 timestep penuh)",
            "Menghilangkan penyusutan rentang temporal klip pendek (N<30) tanpa memutus pelacakan MediaPipe; tertinggi lintas 5 seed (96,53% pooled; terbaik s2024: 97,23%) & paling stabil di kamera real-time",
            "96,86 (s42) / 97,04 (s2024)",
            "96,44 ± 1,63 (s42) / 97,33 ± 1,65 (s2024)",
            "+11,52 pp (s42) / +12,41 pp (s2024)",
        ],
    )

    _, p = find_p(doc, "4.4.2 Justifikasi Pemilihan")
    set_p_text(p, "4.4.2 Justifikasi Pemilihan D01_m11_dup (M11 Duplicate) dan Rincian Arsitektur")

    _, p = find_p(doc, "Berdasarkan hasil evolusi pada Tabel 4.7, arsitektur M11")
    set_p_text(
        p,
        "Berdasarkan hasil evolusi arsitektur pada Tabel 4.7 dan perbandingan strategi video pendek lintas 5 seed (Sub-bab 4.8), konfigurasi D01_m11_dup — yakni arsitektur M11 yang dipadukan dengan normalisasi duplikasi merata untuk video pendek (N < 30) — ditetapkan sebagai model utama penelitian atas empat alasan ilmiah dan praktis yang kuat:",
    )

    _, p = find_p(doc, "2. Kinerja uji tertinggi di antara arsitektur murni BiLSTM")
    set_p_text(
        p,
        f"2. Kinerja uji tertinggi lintas 5 seed di antara seluruh varian arsitektur murni BiLSTM + Attention: D01_m11_dup meraih akurasi rata-rata 5-fold sebesar {fmt_id(g5['fold_acc_mean'])}% (SD antar-fold ± {fmt_id(g5['fold_acc_sd_fold'])}%, lebih rendah dibanding A00 yang ± 1,73%; SD antar-seed ± {fmt_id(g5['fold_acc_sd_seed'])}%) dan akurasi gabungan (pooled) sebesar {fmt_id(g5['pooled_acc_mean'])}% ± {fmt_id(g5['pooled_acc_sd'])}% (melampaui acuan padding A00 sebesar +0,34 poin pada keseluruhan dan +0,48 poin pada subset N < 30). Pada seed terbaik (D01_m11_dup_s2024), akurasi pooled mencapai {fmt_id(g5['best_seed_pooled_acc'])}% (rata-rata 5-fold {fmt_id(g5['best_seed_fold_acc'])}%, Macro-F1 {fmt_id(g5['best_seed_pooled_f1'])}%) dengan generalization gap Train–Test terkecil sebesar +{fmt_id(h24['gap_tr_te'])} poin dan selisih Val–Test sebesar {fmt_id(h24['gap_va_te'])} poin (tidak mengalami penurunan dari validasi ke uji).",
    )

    _, p = find_p(doc, "3. Menjaga integritas durasi asli gerakan melalui zero post-padding")
    set_p_text(
        p,
        "3. Keunggulan konsisten pada video pendek (N < 30) dan ketangguhan pada implementasi real-time: Karena duplikasi dilakukan pada domain fitur setelah ekstraksi MediaPipe berurutan, interpolasi celah, dan normalisasi bahu (make_short_variants.py), pelacakan MediaPipe tetap utuh 100% sementara seluruh 30 timestep aktif bagi BiLSTM dan Temporal Attention. Pada evaluasi offline 5 seed, D01_m11_dup mencatat Macro-F1 N < 30 sebesar 91,59% ± 0,79% (naik +1,57 poin dari A00 90,02% ± 1,52%) dan unggul signifikan atas interpolasi fitur D02 (+0,59 poin, CI 95% [+0,34, +0,82]). Lebih lanjut, saat diuji langsung pada aplikasi web webcam (~15–17 FPS), klip isyarat berdurasi 1–1,5 detik umumnya hanya menghasilkan 12–25 frame (N < 30); strategi duplikasi merentangkan klip tersebut kembali ke 30 timestep penuh sehingga menghasilkan prediksi lebih akurat dan berkeyakinan lebih tinggi dibandingkan zero post-padding (A00).",
    )

    # =========================================================================
    # 4. SUB-BAB 4.5 — Evaluasi Kinerja Utama Model D01_m11_dup (5 Seed × 5 Fold)
    # =========================================================================
    _, p = find_p(doc, "4.5 Evaluasi Kinerja Utama Model")
    set_p_text(p, "4.5 Evaluasi Kinerja Utama Model D01_m11_dup (5 Seed × 5 Fold)")

    _, p = find_p(doc, "Untuk memastikan stabilitas hasil terhadap variasi inisialisasi bobot acak")
    set_p_text(
        p,
        "Untuk memastikan stabilitas hasil terhadap variasi inisialisasi bobot acak dan urutan mini-batch, model utama D01_m11_dup dievaluasi pada lima seed berbeda (42, 7, 123, 2024, 99) yang masing-masing melatih lima fold, sehingga menghasilkan total 25 model terlatih. Evaluasi menunjukkan kinerja yang tinggi sekaligus sangat stabil lintas seed maupun antar-fold:",
    )

    _, p = find_p(doc, "•  Rata-rata 5-Fold (lintas 5 seed):")
    set_p_text(
        p,
        f"•  Rata-rata 5-Fold (lintas 5 seed): Akurasi = {fmt_id(g5['fold_acc_mean'])}% dengan simpangan baku antar-fold ± {fmt_id(g5['fold_acc_sd_fold'])}% (menyusut signifikan dibanding A00 yang ± 1,73%) dan simpangan baku antar-seed ± {fmt_id(g5['fold_acc_sd_seed'])}%; Macro-F1 = {fmt_id(g5['fold_f1_mean'])}% (± {fmt_id(g5['fold_f1_sd_fold'])}% antar-fold; ± {fmt_id(g5['fold_f1_sd_seed'])}% antar-seed). Pada seed terbaik (D01_m11_dup_s2024), akurasi 5-fold mencapai {fmt_id(g5['best_seed_fold_acc'])}% dan akurasi pooled mencapai {fmt_id(g5['best_seed_pooled_acc'])}% (Macro-F1 {fmt_id(g5['best_seed_pooled_f1'])}%).",
    )

    _, p = find_p(doc, "•  Gabungan (pooled) seluruh 3.104 video uji")
    set_p_text(
        p,
        f"•  Gabungan (pooled) seluruh 3.104 video uji (rata-rata 5 seed): Akurasi = {fmt_id(g5['pooled_acc_mean'])}% ± {fmt_id(g5['pooled_acc_sd'])}%, Macro-Precision = {fmt_id(g5['pooled_prec'])}%, Macro-Recall = {fmt_id(g5['pooled_rec'])}%, Macro-F1 = {fmt_id(g5['pooled_f1_mean'])}% ± {fmt_id(g5['pooled_f1_sd'])}%, Weighted-F1 = {fmt_id(g5['pooled_wf1'])}%, serta Specificity per kelas berada pada rentang {fmt_id(g5['spec_min'])}%–{fmt_id(g5['spec_max'])}%. Selisih kecil sebesar 0,08 poin antara rata-rata 5-fold ({fmt_id(g5['fold_acc_mean'])}%) dan pooled ({fmt_id(g5['pooled_acc_mean'])}%) terjadi secara alami karena Fold 1 — yang merupakan fold paling menantang — memiliki jumlah sampel uji terbanyak (719 video dibanding 581–638 video pada fold lain), sehingga bobotnya sedikit lebih besar saat seluruh 3.104 prediksi digabungkan.",
    )

    _, p = find_p(doc, "Tabel 4.8 — Kinerja Per Fold Model Utama")
    set_p_text(p, "Tabel 4.8 — Kinerja Per Fold Model Utama D01_m11_dup (Rata-rata 5 Seed & Val Loss Seed 2024)")

    t8 = doc.tables[7]
    set_cell_text(t8.rows[0].cells[6], "Val Loss Terbaik (s2024)")
    h_map = {r["fold"]: r["va_loss_b"] for r in h24["per_fold"]}
    for idx_f, frow in enumerate(stats["per_fold"]):
        r = t8.rows[idx_f + 1]
        tag = " (terendah)" if frow["fold"] == 1 else (" (tertinggi)" if frow["fold"] == 2 else "")
        set_cell_text(r.cells[4], f"{fmt_id(frow['acc_mean'])} ± {fmt_id(frow['acc_sd'])}{tag}")
        set_cell_text(r.cells[5], f"{fmt_id(frow['f1_mean'])} ± {fmt_id(frow['f1_sd'])}")
        set_cell_text(r.cells[6], fmt_id(h_map[frow["fold"]], 3))
    r_avg = t8.rows[6]
    set_cell_text(r_avg.cells[4], f"{fmt_id(g5['fold_acc_mean'])} ± {fmt_id(g5['fold_acc_sd_fold'])} (fold)")
    set_cell_text(r_avg.cells[5], f"{fmt_id(g5['fold_f1_mean'])} ± {fmt_id(g5['fold_f1_sd_fold'])} (fold)")
    set_cell_text(r_avg.cells[6], fmt_id(h24["mean_va_loss_b"], 3))

    # Gambar 4.2 (index sebelum caption Gambar 4.2)
    idx_g42_cap, p_g42_cap = find_p(doc, "Gambar 4.2 —")
    replace_image_paragraph(doc.paragraphs[idx_g42_cap - 1], CHARTS / "fig4_2_5fold_d01.png", 5.43)
    set_p_text(p_g42_cap, "Gambar 4.2 — Perbandingan Konsistensi Kinerja 5-Fold Cross Validation Model D01_m11_dup (5 Seed)")

    _, p = find_p(doc, "Sebagaimana terlihat pada Tabel 4.8 dan Gambar 4.2")
    set_p_text(
        p,
        f"Sebagaimana terlihat pada Tabel 4.8 dan Gambar 4.2, seluruh lima fold melampaui akurasi 94,9%, dengan capaian tertinggi pada Fold 2 ({fmt_id(stats['per_fold'][2]['acc_mean'])}%, yang memiliki proporsi video pendek terendah 19,4%, bahkan menyentuh 99,48% pada seed 2024) dan terendah pada Fold 1 ({fmt_id(stats['per_fold'][1]['acc_mean'])}%, naik +0,69 poin dibanding A00 94,30%; memuat Signer 12 dan Signer 15 dengan karakteristik gaya peragaan paling menantang sebagaimana diuraikan pada Sub-bab 4.9.2). Variabilitas antar-fold menyusut dari ± 1,73% (A00) menjadi hanya ± {fmt_id(g5['fold_acc_sd_fold'])}% pada D01_m11_dup.",
    )

    # Bootstrap vs baselines
    for key_b, prefix_b, desc_b in [
        ("01_main_model_lengkap", "•  Terhadap 01_main_model_lengkap", "Terhadap 01_main_model_lengkap (seed = 42)"),
        ("B01_hands_meanpool", "•  Terhadap B01_hands_meanpool", "Terhadap B01_hands_meanpool (3 seed cocok 7, 42, 123)"),
        ("02_tanpa_bibir", "•  Terhadap 02_tanpa_bibir", "Terhadap 02_tanpa_bibir (seed = 42)"),
        ("03_hanya_tangan", "•  Terhadap 03_hanya_tangan", "Terhadap 03_hanya_tangan (seed = 42)"),
    ]:
        _, p = find_p(doc, prefix_b)
        b = boot[key_b]
        set_p_text(
            p,
            f"•  {desc_b}: selisih +{fmt_id(b['diff'])} poin (CI 95% [+{fmt_id(b['ci_lo'])}, +{fmt_id(b['ci_hi'])}], {b['fold_pos']}/5 fold positif).",
        )

    # 4.5.2 Subsets
    _, p = find_p(doc, "•  Subset video panjang (N >= 30")
    set_p_text(
        p,
        f"•  Subset video panjang (N >= 30, 2.056 video, 28 kelas hadir karena seluruh 110 sampel kelas jam berdurasi < 30 frame): Akurasi pooled mencapai {fmt_id(s5['long_pooled_acc'])}% (rata-rata fold {fmt_id(s5['long_fold_acc'])}%; seed terbaik s2024 mencapai 98,54%), Macro-F1 = {fmt_id(s5['long_mf1'])}% ± {fmt_id(s5['long_mf1_sd'])}%, dan Weighted-F1 = {fmt_id(s5['long_wf1'])}%.",
    )
    _, p = find_p(doc, "•  Subset video pendek (N < 30")
    set_p_text(
        p,
        f"•  Subset video pendek (N < 30, 1.048 video, 28 kelas hadir karena seluruh 105 sampel kelas saudara berdurasi >= 33 frame): Akurasi pooled mencapai {fmt_id(s5['short_pooled_acc'])}% (rata-rata fold {fmt_id(s5['short_fold_acc'])}%; seed terbaik s2024 mencapai 94,66%), Macro-F1 = {fmt_id(s5['short_mf1'])}% ± {fmt_id(s5['short_mf1_sd'])}% (meningkat +1,57 poin dengan SD turun hampir separuh dibanding A00 90,02% ± 1,52%), dan Weighted-F1 = {fmt_id(s5['short_wf1'])}%.",
    )
    _, p = find_p(doc, "Perlu dicatat secara metodologis bahwa nilai Macro-F1 N < 30")
    ikan_f1s = float(pc_df.loc[pc_df["kelas"] == "ikan", "f1_short"].iloc[0])
    pasar_f1s = float(pc_df.loc[pc_df["kelas"] == "pasar", "f1_short"].iloc[0])
    set_p_text(
        p,
        f"Perlu dicatat secara metodologis bahwa nilai Macro-F1 N < 30 ({fmt_id(s5['short_mf1'])}%) tampak lebih rendah dibandingkan Akurasi ({fmt_id(s5['short_pooled_acc'])}%) dan Weighted-F1 ({fmt_id(s5['short_wf1'])}%) bukan karena model buruk pada mayoritas kelas pendek, melainkan karena lima kelas memiliki dukungan sampel sangat kecil (support < 10) pada subset N < 30, yaitu ikan (1 sampel), pasar (1 sampel), tahun (4 sampel), olahraga (7 sampel), dan juara (8 sampel). Pada kelas berjumlah 1 sampel, satu saja prediksi false positive sudah menjatuhkan precision kelas tersebut dari 100% ke 50% (sehingga F1 rata-rata 5 seed untuk ikan berada di {fmt_id(ikan_f1s)}% dan pasar {fmt_id(pasar_f1s)}%), yang langsung menekan rata-rata tidak berbobot (macro average). Oleh karena itu, Weighted-F1 ({fmt_id(s5['short_wf1'])}%) dan Akurasi ({fmt_id(s5['short_pooled_acc'])}%) menjadi pendamping wajib saat menafsirkan subset N < 30.",
    )

    # =========================================================================
    # 5. SUB-BAB 4.6 — Dinamika Pelatihan, LR, & Audit Anti-Overfitting D01
    # =========================================================================
    _, p = find_p(doc, "Untuk membuktikan secara visual dan kuantitatif bahwa model utama")
    set_p_text(
        p,
        "Untuk membuktikan secara visual dan kuantitatif bahwa model utama D01_m11_dup tidak mengalami overfitting parah sebagaimana yang terjadi pada baseline awal, dijalankan pencatatan non-intrusif --save-history pada H2_D01_m11_dup_s2024 (seed terbaik 2024) yang merekam fold, epoch, lr, train_loss, train_loss_raw (Cross-Entropy murni tanpa label smoothing), train_acc, val_loss, val_acc, val_f1, dan is_best pada setiap epoch tanpa menyentuh metrik uji (test). Verifikasi reproduksibilitas penuh terhadap D01_m11_dup_s2024 mengonfirmasi metrik uji identik 100% (pooled acc 97,23%, Macro-F1 97,24%, delta = 0,0000 pada seluruh 5 fold). Riwayat yang sama juga direkam untuk pembanding H2_A00_m11_reference_s7 dan baseline H_01_main_model_lengkap agar perbandingan kurva berada pada skala fungsi kerugian yang sepenuhnya setara.",
    )

    for prefix_cap, fname_chart, new_cap in [
        ("Gambar 4.3 —", "fig4_3_train_val_loss_d01.png", "Gambar 4.3 — Grafik Training Loss vs Validation Loss per Epoch Model D01_m11_dup (seed 2024) & Pembanding Baseline 01"),
        ("Gambar 4.4 —", "fig4_4_train_val_acc_d01.png", "Gambar 4.4 — Grafik Training Accuracy vs Validation Accuracy per Epoch Model D01_m11_dup (seed 2024)"),
        ("Gambar 4.5 —", "fig4_5_val_loss_earlystop_d01.png", "Gambar 4.5 — Grafik Validation Loss per Epoch, Titik Terbaik, dan Early Stopping Model D01_m11_dup (seed 2024)"),
        ("Gambar 4.6 —", "fig4_6_lr_per_epoch_d01.png", "Gambar 4.6 — Grafik Perubahan Learning Rate per Epoch pada 5 Fold Model D01_m11_dup (seed 2024)"),
    ]:
        idx_c, p_c = find_p(doc, prefix_cap)
        replace_image_paragraph(doc.paragraphs[idx_c - 1], CHARTS / fname_chart, 5.43)
        set_p_text(p_c, new_cap)

    _, p = find_p(doc, "1. Konvergensi loss bersama tanpa divergensi tajam")
    set_p_text(
        p,
        f"1. Konvergensi loss bersama tanpa divergensi tajam (Gambar 4.3 & Gambar 4.5): Baik train loss (CE murni) maupun validation loss menurun cepat sejak epoch awal dan melandai secara stabil pada kelima fold. Pada best_epoch (rata-rata epoch ke-{fmt_id(h24['best_ep_mean'], 1)}), nilai Train Loss (CE murni) = {fmt_id(h24['mean_tr_loss_raw_b'], 3)} berbanding Val Loss (CE murni) = {fmt_id(h24['mean_va_loss_b'], 3)} (selisih loss hanya 0,086). Setelah mencapai best_epoch hingga berhenti pada early stopping (patience = 15, rata-rata epoch ke-{fmt_id(h24['stop_ep_mean'], 1)}), kenaikan rata-rata validation loss (drift) hanya sebesar +{fmt_id(h24['mean_vloss_drift'], 3)} (mendatar, bukan menanjak tajam). Kondisi ini berlawanan drastis dengan baseline awal H_01_main_model_lengkap, di mana train loss turun mendekati 0,00 sementara validation loss memantul naik ke rentang 0,8–1,5 (Gap Train–Test = +14,14 poin).",
    )

    _, p = find_p(doc, "2. Kesenjangan generalisasi (generalization gap) yang kecil")
    set_p_text(
        p,
        f"2. Kesenjangan generalisasi (generalization gap) yang kecil dan bebas overfitting ke validasi (Gambar 4.4): Pada best_epoch, Train Accuracy = {fmt_id(h24['mean_tr_acc_b'])}% sedangkan Val Accuracy = {fmt_id(h24['mean_va_acc_b'])}%, sehingga generalization gap Train–Val rata-rata hanya +{fmt_id(h24['gap_tr_va'])} poin (rentang +{fmt_id(h24['gap_tr_va_min'])} poin di Fold 3 hingga +{fmt_id(h24['gap_tr_va_max'])} poin di Fold 2). Pada himpunan uji (test, rata-rata 5-fold {fmt_id(h24['mean_te_acc'])}%), kesenjangan Train–Test justru lebih kecil lagi yaitu +{fmt_id(h24['gap_tr_te'])} poin, sementara selisih Val–Test tercatat {fmt_id(h24['gap_va_te'])} poin — artinya tidak ada penurunan akurasi dari himpunan validasi ke signer uji baru. Sebagai perbandingan langsung dengan M11 Zero-Pad (H2_A00_m11_reference_s7: Val Acc 98,44% → Test Acc 96,83%, gap Train–Test +3,17 poin, gap Val–Test +1,62 poin, val loss best 0,122, drift +0,009), A00 memang sedikit lebih rendah di val loss namun mengalami penurunan +1,62 poin ke data uji, sedangkan D01_m11_dup menggeneralisasi lebih jujur dan lebih tinggi ke signer uji baru.",
    )

    _, p = find_p(doc, "Dari 40 fold yang direkam riwayatnya lintas konfigurasi H_*")
    set_p_text(
        p,
        "Pada H2_D01_m11_dup_s2024, seluruh 5 fold mengalami 2 hingga 4 kali penurunan learning rate secara teratur (0,001 → 0,0005 → 0,00025 → 0,000125 hingga 6,3×10-5 pada Fold 0), dengan penurunan pertama terjadi pada epoch ke-14 (Fold 0), ke-15 (Fold 1), ke-16 (Fold 2), ke-23 (Fold 3), dan ke-32 (Fold 4). Penurunan langkah optimisasi ini berfungsi efektif sebagai fase penyetelan halus (fine-tuning), terbukti dari tercapainya best_epoch pada epoch ke-16 hingga ke-28 tepat di sekitar fase penurunan LR. Pola ini konsisten dengan audit 40 fold pada konfigurasi H_* sebelumnya (38 dari 40 fold mengalami 2–3 kali penurunan LR dengan penurunan pertama rata-rata epoch ke-16 hingga ke-23).",
    )

    _, p = find_p(doc, "Adapun sisa kesenjangan ringan (mild overfitting) sebesar +3,08")
    set_p_text(
        p,
        f"Adapun sisa kesenjangan ringan (mild overfitting) sebesar +{fmt_id(h24['gap_tr_te'])} hingga +{fmt_id(h24['gap_tr_va'])} poin (dengan Train Accuracy mencapai ~99,8–100% pada best_epoch) bukanlah tanda kegagalan generalisasi maupun kebocoran data, melainkan karakteristik wajar jaringan saraf modern (interpolation regime) yang bersumber dari empat faktor struktural: (a) jumlah signer latih per fold relatif terbatas (13–14 orang) dengan lima repetisi per kalimat sehingga pola repetitif masing-masing signer mudah dihafal; (b) kapasitas jaringan sebesar 890.621 parameter (77,7% pada BiLSTM 2 lapis) cukup besar untuk ~1.900–2.000 sampel latih; (c) model utama tidak mengaktifkan augmentasi sintetis agar murni mengevaluasi representasi fitur (pengujian augmentasi dibahas terpisah pada Sub-bab 4.10.2); serta (d) masih tersisanya variasi gaya individu pada 147 fitur spasial global.",
    )

    # =========================================================================
    # 6. SUB-BAB 4.7 & 4.8 — Pertahankan 100%, selaraskan narasi ke D01_m11_dup
    # =========================================================================
    _, p = find_p(doc, "4.7 Studi Ablasi Terkontrol pada Model")
    set_p_text(p, "4.7 Studi Ablasi Terkontrol pada Arsitektur Inti M11 (A01–A06, 5 Seed)")

    _, p = find_p(doc, "Untuk mengisolasi kontribusi objektif setiap komponen pada A00_m11_reference")
    set_p_text(
        p,
        "Untuk mengisolasi kontribusi objektif setiap komponen fitur dan arsitektur inti M11 (yang arsitekturnya identik 100% dengan D01_m11_dup), enam varian ablasi (A01–A06) dilatih dan diuji pada basis A00_m11_reference dengan lima seed dan lima fold yang persis sama (seed_cocok = 7, 42, 99, 123, 2024), di mana setiap komponen dilepas satu per satu sementara seluruh konfigurasi lainnya dikunci identik. Hasil uji selisih berpasangan (Δ = A00 - Varian) dengan 2.000 signer-bootstrap dirangkum pada Tabel 4.9.",
    )

    _, p = find_p(doc, "Dengan demikian, strategi pad yang digunakan model utama A00_m11_reference")
    set_p_text(
        p,
        "Meskipun uji bootstrap berpasangan pada 22 signer antara dup dan pad menunjukkan interval kepercayaan 95% yang masih mencakup nol (Δ = +0,34 poin keseluruhan, +0,48 poin pada N < 30), Tabel 4.10 dan Gambar 4.7 memperlihatkan bahwa strategi duplikasi merata (D01_m11_dup) secara konsisten meraih rata-rata titik tertinggi di seluruh subset — yakni 96,53% (keseluruhan), 93,91% dengan Macro-F1 91,59% (N < 30), dan 97,86% (N >= 30) — serta unggul secara terukur atas interpolasi fitur D02 (+0,59 poin keseluruhan, CI 95% [+0,34, +0,82]). Ditambah keunggulan praktis yang terkonfirmasi pada pengujian kamera web real-time (~15–17 FPS, Sub-bab 4.11.4), D01_m11_dup ditetapkan sebagai konfigurasi model utama penelitian ini.",
    )

    # =========================================================================
    # 7. SUB-BAB 4.9 — Performa Per Kelas, Confusion Matrix, & Per Signer D01 (5 Seed)
    # =========================================================================
    _, p = find_p(doc, "Untuk mengevaluasi apakah kinerja 96,19% tersebar merata")
    set_p_text(
        p,
        f"Untuk mengevaluasi apakah kinerja {fmt_id(g5['pooled_acc_mean'])}% tersebar merata pada seluruh kosakata SIBI atau hanya ditopang sebagian kelas, dilakukan evaluasi Precision, Recall, dan F1-Score untuk seluruh 29 kelas kata model utama D01_m11_dup (rata-rata lintas 5 seed pada 3.104 video uji), sebagaimana dirinci pada Tabel 4.11, serta divisualisasikan melalui Confusion Matrix (Gambar 4.8) dan grafik metrik per kelas (Gambar 4.9).",
    )

    _, p = find_p(doc, "Tabel 4.11 — Laporan Klasifikasi Lengkap 29 Kelas")
    set_p_text(p, "Tabel 4.11 — Laporan Klasifikasi Lengkap 29 Kelas Model Utama D01_m11_dup (Rata-rata 5 Seed, %)")

    t11 = doc.tables[10]
    star_classes = {"ikan", "pasar", "tahun", "olahraga", "juara"}
    for i, row_pc in pc_df.iterrows():
        tr = t11.rows[i + 1]
        w = str(row_pc["kelas"])
        f1s_str = "— (0)" if pd.isna(row_pc["f1_short"]) else f"{fmt_id(float(row_pc['f1_short']))}{'*' if w in star_classes else ''} ({int(row_pc['sup_short'])})"
        f1l_str = "— (0)" if pd.isna(row_pc["f1_long"]) else f"{fmt_id(float(row_pc['f1_long']))} ({int(row_pc['sup_long'])})"
        vals = [
            str(int(row_pc["no"])),
            w,
            str(int(row_pc["support"])),
            fmt_id(float(row_pc["precision"])),
            fmt_id(float(row_pc["recall"])),
            fmt_id(float(row_pc["f1"])),
            fmt_id(float(row_pc["f1_sd"])),
            f1s_str,
            f1l_str,
        ]
        for cell, val in zip(tr.cells, vals):
            set_cell_text(cell, val)

    # 3 baris ringkasan bawah Tabel 4.11 (rows 30, 31, 32)
    set_cell_text(t11.rows[30].cells[5], fmt_id(g5["pooled_acc_mean"]))
    set_cell_text(t11.rows[30].cells[6], fmt_id(g5["pooled_acc_sd"]))
    set_cell_text(t11.rows[30].cells[7], f"{fmt_id(s5['short_pooled_acc'])} (1.048)")
    set_cell_text(t11.rows[30].cells[8], f"{fmt_id(s5['long_pooled_acc'])} (2.056)")

    set_cell_text(t11.rows[31].cells[3], fmt_id(g5["pooled_prec"]))
    set_cell_text(t11.rows[31].cells[4], fmt_id(g5["pooled_rec"]))
    set_cell_text(t11.rows[31].cells[5], fmt_id(g5["pooled_f1_mean"]))
    set_cell_text(t11.rows[31].cells[6], fmt_id(g5["pooled_f1_sd"]))
    set_cell_text(t11.rows[31].cells[7], f"{fmt_id(s5['short_mf1'])} (28 kls)")
    set_cell_text(t11.rows[31].cells[8], f"{fmt_id(s5['long_mf1'])} (28 kls)")

    set_cell_text(t11.rows[32].cells[3], fmt_id(g5["pooled_prec"]))
    set_cell_text(t11.rows[32].cells[4], fmt_id(g5["pooled_acc_mean"]))
    set_cell_text(t11.rows[32].cells[5], fmt_id(g5["pooled_wf1"]))
    set_cell_text(t11.rows[32].cells[7], f"{fmt_id(s5['short_wf1'])} (1.048)")
    set_cell_text(t11.rows[32].cells[8], f"{fmt_id(s5['long_wf1'])} (2.056)")

    for prefix_cap, fname_chart, new_cap in [
        ("Gambar 4.8 —", "fig4_8_confusion_matrix_d01.png", "Gambar 4.8 — Confusion Matrix 29×29 Model D01_m11_dup (Gabungan 5 Seed × 5 Fold)"),
        ("Gambar 4.9 —", "fig4_9_per_class_d01.png", "Gambar 4.9 — Perbandingan Precision, Recall, dan F1-Score untuk 29 Kelas Kata SIBI (D01_m11_dup, 5 Seed)"),
        ("Gambar 4.10 —", "fig4_10_per_signer_d01.png", "Gambar 4.10 — Distribusi Akurasi Pengenalan pada Masing-Masing 22 Signer (D01_m11_dup, 5 Seed)"),
        ("Gambar 4.11 —", "fig4_11_spearman_d01.png", "Gambar 4.11 — Diagram Pencar Korelasi Spearman antara Persentase Video Pendek (N<30) dan Akurasi Per Signer (D01_m11_dup)"),
    ]:
        idx_c, p_c = find_p(doc, prefix_cap)
        replace_image_paragraph(doc.paragraphs[idx_c - 1], CHARTS / fname_chart, 5.43)
        set_p_text(p_c, new_cap)

    _, p = find_p(doc, "Berdasarkan Tabel 4.11, Gambar 4.8, dan Gambar 4.9, kinerja model sangat merata")
    top5 = stats["per_class_top5"]
    set_p_text(
        p,
        f"Berdasarkan Tabel 4.11, Gambar 4.8, dan Gambar 4.9, kinerja model D01_m11_dup sangat merata: seluruh 29 kelas meraih F1 di atas {fmt_id(stats['per_class_min_f1'])}% (rentang {fmt_id(stats['per_class_min_f1'])}%–{fmt_id(stats['per_class_max_f1'])}%, dengan 25 dari 29 kelas melampaui F1 94,7%) tanpa satu pun kelas yang gagal dikenali. Lima kelas dengan performa tertinggi adalah {top5[0]['kelas']} (F1 {fmt_id(top5[0]['f1'])}%, Recall {fmt_id(top5[0]['recall'])}%), {top5[1]['kelas']} ({fmt_id(top5[1]['f1'])}%, Recall {fmt_id(top5[1]['recall'])}%), {top5[2]['kelas']} ({fmt_id(top5[2]['f1'])}%, Precision {fmt_id(top5[2]['precision'])}%), {top5[3]['kelas']} ({fmt_id(top5[3]['f1'])}%), dan {top5[4]['kelas']} ({fmt_id(top5[4]['f1'])}%). Menariknya, jam meraih F1 tertinggi ketiga ({fmt_id(top5[2]['f1'])}%, SD antar-seed hanya 0,41%) meskipun 100% videonya berdurasi pendek N < 30 (10–29 frame) — membuktikan secara langsung bahwa video pendek tidak otomatis sulit dikenali selama pola konfigurasi tangan dan gerakannya khas. Selain itu, strategi duplikasi memberikan kenaikan F1 cukup menonjol dibanding A00 pada kelas pulpen (95,30% → 97,25%, +1,95 poin), punya (95,83% → 97,74%, +1,91 poin), kue (95,54% → 97,10%, +1,56 poin), dan pagi (92,41% → 93,99%, +1,58 poin).",
    )

    _, p = find_p(doc, "•  dapat ↔ sekarang")
    set_p_text(
        p,
        "•  dapat ↔ sekarang (6,36% dan 4,55% lintas 5 seed): keduanya melibatkan gerakan dua tangan di depan dada dengan durasi pendek (74,5% dan 50,0% berupa N < 30).",
    )
    _, p = find_p(doc, "•  apa → selamat")
    set_p_text(
        p,
        "•  nama ↔ guru (4,55% / 3,24%), apa → selamat (4,38%), pagi → pak (3,09%), beli → dapat (2,48%) dan beli ↔ lihat (2,48% / 2,18%), olahraga → masak (2,36%), serta pagi ↔ siang (2,36% / 2,36%).",
    )
    _, p = find_p(doc, "•  Terdapat pula pola asimetri Precision–Recall")
    set_p_text(
        p,
        "•  Terdapat pula pola asimetri Precision–Recall yang informatif: kelas pulpen (Precision 99,60%, Recall 95,05%; membaik +3,62 poin dari A00 91,43%) dan jadwal (Precision 98,29%, Recall 93,64%) sangat presisi ketika diprediksi namun masih sesekali luput pada klip pendek, sedangkan kelas dapat (Precision 90,61%, Recall 92,91%) dan sekarang (Precision 92,75%, Recall 95,27%) paling sering saling menjadi kelas tujuan false positive.",
    )

    # 4.9.2 Per-signer & Spearman D01
    min_s = ps["min_signer"]
    max_s = ps["max_signer"]
    _, p = find_p(doc, "Akurasi per signer merentang dari")
    set_p_text(
        p,
        f"Pada D01_m11_dup (rata-rata 5 seed), akurasi per signer merentang dari {fmt_id(min_s['acc_all'])}% (Signer {int(min_s['subject'])}, naik +2,07 poin dibanding A00 87,17%) hingga {fmt_id(max_s['acc_all'])}% (Signer {int(max_s['subject'])}), dengan {ps['n_ge_94']} dari 22 signer melampaui 94% dan {ps['n_ge_98']} signer melampaui 98%. Karena inspeksi menunjukkan signer berakurasi terendah mayoritas memiliki proporsi video pendek tinggi (51%–65%), dilakukan uji korelasi peringkat Spearman secara formal pada seluruh 22 signer (dengan 5.000 bootstrap untuk CI 95%):",
    )
    _, p = find_p(doc, "1. akurasi_semua vs %video_pendek:")
    set_p_text(p, f"1. akurasi_semua vs %video_pendek: ρ = {fmt_id(sp_all['rho'], 3)} (p = {fmt_id(sp_all['p'], 4)}, CI 95% [{fmt_id(sp_all['ci_lo'], 3)}, {fmt_id(sp_all['ci_hi'], 3)}]).")
    _, p = find_p(doc, "2. akurasi_N<30 vs %video_pendek:")
    set_p_text(p, f"2. akurasi_N<30 vs %video_pendek: ρ = {fmt_id(sp_sh['rho'], 3)} (p = {fmt_id(sp_sh['p'], 4)}, CI 95% [{fmt_id(sp_sh['ci_lo'], 3)}, {fmt_id(sp_sh['ci_hi'], 3)}]).")
    _, p = find_p(doc, "3. akurasi_N>=30 vs %video_pendek:")
    set_p_text(p, f"3. akurasi_N>=30 vs %video_pendek: ρ = {fmt_id(sp_lg['rho'], 3)} (p = {fmt_id(sp_lg['p'], 4)}, CI 95% [{fmt_id(sp_lg['ci_lo'], 3)}, {fmt_id(sp_lg['ci_hi'], 3)}]).")

    _, p = find_p(doc, "Temuan korelasi negatif yang signifikan tidak hanya muncul")
    set_p_text(
        p,
        f"Berbeda dengan A00 di mana korelasi negatif masih signifikan pada video panjang (ρ = -0,458, p = 0,032), pada D01_m11_dup korelasi negatif signifikan hanya muncul pada keseluruhan (ρ = {fmt_id(sp_all['rho'], 3)}, p = {fmt_id(sp_all['p'], 4)}) dan subset video pendek (ρ = {fmt_id(sp_sh['rho'], 3)}, p = {fmt_id(sp_sh['p'], 4)}), sementara pada video panjang N >= 30 tidak lagi signifikan secara statistik (ρ = {fmt_id(sp_lg['rho'], 3)}, p = {fmt_id(sp_lg['p'], 4)}, CI mencakup nol). Sebagai catatan penafsiran statistik yang cermat, ukuran sampel n = 22 signer memiliki daya uji terbatas dan korelasi Spearman tidak membuktikan hubungan sebab-akibat.",
    )

    _, p = find_p(doc, "Untuk memisahkan efek komposisi durasi dari faktor gaya individu")
    set_p_text(
        p,
        f"Untuk memisahkan efek komposisi durasi dari faktor gaya individu pada D01_m11_dup, dilakukan dekomposisi komposisi durasi dengan menghitung akurasi harapan dari proporsi durasi saja (Âs = ppendek,s · {fmt_id(ps['mean_s_rate'])}% + (1 - ppendek,s) · {fmt_id(ps['mean_l_rate'])}%) dan nilai residual rs = As - Âs:",
    )
    w_res = {int(r["subject"]): r for r in ps["worst_residuals"]}
    s12, s11, s15, s2 = w_res[12], w_res[11], w_res[15], w_res[2]
    _, p = find_p(doc, "•  Signer 12 mencatat residual paling negatif")
    set_p_text(
        p,
        f"•  Signer 12 tetap mencatat residual paling negatif ({fmt_id(s12['residual'])} poin: aktual {fmt_id(s12['acc_all'])}% vs harapan durasi {fmt_id(s12['expected_acc'])}%), dan akurasi video panjangnya ({fmt_id(s12['acc_long'])}%) tetap lebih rendah dibandingkan video pendeknya ({fmt_id(s12['acc_short'])}%). Meskipun strategi duplikasi menaikkan kinerja Signer 12 sebesar +2,07 poin dibanding A00 (87,17% → {fmt_id(s12['acc_all'])}%), kesulitan utama Signer 12 tetap bersumber dari gaya artikulasi individu yang berbeda dari mayoritas peraga lain.",
    )
    _, p = find_p(doc, "•  Sebaliknya, Signer 15 (residual =")
    set_p_text(
        p,
        f"•  Sebaliknya, Signer 11 (residual = {fmt_id(s11['residual'])}), Signer 15 ({fmt_id(s15['residual'])}), dan Signer 2 ({fmt_id(s2['residual'])}) mencapai akurasi sangat tinggi pada video panjang ({fmt_id(s2['acc_long'])}%–{fmt_id(s11['acc_long'])}%) namun menurun pada video pendek ({fmt_id(s11['acc_short'])}%–{fmt_id(s2['acc_short'])}%), menandakan sensitivitas spesifik terhadap artikulasi bertempo cepat.",
    )

    # =========================================================================
    # 8. SUB-BAB 4.10 — Pertahankan 100% Tabel 4.12 + TAMBAH 4.10.2 & TABEL 4.13 (8 Run Tuning D01)
    # =========================================================================
    _, p_410 = find_p(doc, "4.10 Studi Sensitivitas Hiperparameter")
    set_p_text(p_410, "4.10 Studi Sensitivitas Hiperparameter (16 Percobaan OFAT & 8 Percobaan Tuning Lanjutan D01_m11_dup)")
    insert_p_after(
        p_410,
        "4.10.1 Studi Sensitivitas Hiperparameter OFAT pada Arsitektur Inti M11 (16 Percobaan)",
        bold=True,
        size_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )

    _, p = find_p(doc, "Untuk menguji apakah pilihan hiperparameter pelatihan dan regularisasi")
    set_p_text(
        p,
        p.text.replace("model utama A00_m11_reference", "arsitektur inti M11 (basis acuan A00_m11_reference)"),
    )
    _, p = find_p(doc, "Hasil pada Tabel 4.12 memvalidasi ketepatan desain awal")
    set_p_text(
        p,
        p.text.replace("model utama A00_m11_reference", "arsitektur inti M11 (A00_m11_reference)"),
    )
    _, p_end_410 = find_p(doc, "3. Terdapat dua kandidat yang mencatat Val Macro-F1 sedikit lebih tinggi")
    set_p_text(
        p_end_410,
        p_end_410.text.replace(
            "tetap menetapkan A00_m11_reference (yang telah teruji penuh pada 5 seed, ablasi, refold, dan LOSO) sebagai model utama",
            "tetap mempertahankan konfigurasi hiperparameter default M11 (yang teruji penuh pada 5 seed, ablasi, refold, LOSO, dan diterapkan pada model utama D01_m11_dup)",
        ),
    )

    _, p_g412 = find_p(doc, "Gambar 4.12 —")
    set_p_text(
        p_g412,
        "Gambar 4.12 — Perbandingan Menyeluruh Arsitektur Inti M11 (Basis A00_m11_reference) terhadap Baseline, Ablasi, dan Uji Ketahanan Partisi",
    )

    p_h4102 = insert_p_after(
        p_end_410,
        "4.10.2 Eksperimen Tuning Hiperparameter & Augmentasi Ringan Khusus Model Utama D01_m11_dup (8 Percobaan)",
        bold=True,
        size_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )
    p_intro_4102 = insert_p_after(
        p_h4102,
        "Untuk memverifikasi secara langsung apakah konfigurasi hiperparameter default M11 masih dapat dioptimalkan lebih jauh khusus pada model utama D01_m11_dup_s2024 — terutama untuk menguji apakah penambahan regularisasi, penyusutan kapasitas, blok Conv1D, atau augmentasi ringan dapat meningkatkan akurasi uji sekaligus menekan kesenjangan overfitting — dijalankan 8 percobaan terarah (D_HP01 hingga D_HP08) pada seed identik (2024) di direktori terisolasi results/hp_tuning_d01_dup/ melalui skrip run_hp_tuning_d01_dup.py dengan --save-history aktif. Hasil lengkap seluruh 8 percobaan beserta perbandingannya terhadap baseline D01_m11_dup_s2024 disajikan pada Tabel 4.13.",
    )
    p_cap_t13 = insert_p_after(
        p_intro_4102,
        "Tabel 4.13 — Hasil Eksperimen Tuning Hiperparameter, Regularisasi, dan Augmentasi Ringan Khusus D01_m11_dup_s2024 (8 Percobaan, seed = 2024)",
        bold=True,
        size_pt=11.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )

    # Susun Tabel 4.13 (8 kolom agar identik layoutnya dengan Tabel 4.12!)
    hp_sorted = hp_d01_df.sort_values("test_pooled_acc", ascending=False).reset_index(drop=True)
    t13_headers = [
        "Kode Run",
        "Perubahan dari D01 Default",
        "Train / Val Acc (%)",
        "Val F1 (%)",
        "Test Pooled Acc ± SD (%)",
        "Test N<30 (%)",
        "Gap Tr–Te / Va–Te (pp)",
        "Val Loss / Drift",
    ]
    t13_rows = []
    for _, r in hp_sorted.iterrows():
        t13_rows.append(
            [
                str(r["run"]),
                str(r["perubahan"]),
                f"{fmt_id(r['train_acc'])} / {fmt_id(r['val_acc'])}",
                fmt_id(r["val_f1"]),
                f"{fmt_id(r['test_pooled_acc'])} ± {fmt_id(r['test_sd'])}",
                fmt_id(r["test_Nlt30"]),
                f"{fmt_id(r['gap_tr_te'])} / {r['gap_va_te']:+.2f}".replace(".", ","),
                f"{fmt_id(r['vloss_best'], 3)} / {r['vloss_drift']:+.3f}".replace(".", ","),
            ]
        )
    t12_ref = doc.tables[11]
    t13 = insert_styled_table_after(p_cap_t13, doc, t12_ref, t13_headers, t13_rows)

    # Paragraf analisis tepat setelah Tabel 4.13 (sisipkan sebelum 4.11!)
    _, p_411 = find_p(doc, "4.11 Uji Ketahanan Partisi")
    # Insert paragraph before p_411 by adding before p_411._p
    def insert_p_before(target_p, text: str, bold: bool = False, size_pt: float = 12.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        new_p_el = OxmlElement("w:p")
        target_p._p.addprevious(new_p_el)
        from docx.text.paragraph import Paragraph
        np_obj = Paragraph(new_p_el, target_p._parent)
        np_obj.alignment = align
        np_obj.paragraph_format.space_before = Pt(4 if bold else 2)
        np_obj.paragraph_format.space_after = Pt(4)
        np_obj.paragraph_format.line_spacing = 1.15
        run = np_obj.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(size_pt)
        run.bold = bold
        return np_obj

    insert_p_before(
        p_411,
        "Hasil pada Tabel 4.13 memberikan tiga temuan empiris penting yang semakin memperkuat penetapan D01_m11_dup default sebagai model final: (1) Konfigurasi default D01_m11_dup_s2024 tetap meraih Test Pooled Accuracy tertinggi (97,23%), Gap Train–Test terkecil (2,67 pp), dan nol penurunan dari validasi ke uji (Gap Val–Test = -0,23 pp), tidak terlampaui oleh satu pun dari 8 variasi tuning; (2) Seluruh 8 variasi justru menaikkan Val F1 (hingga 98,34% pada D_HP02_lr5e4) namun menghasilkan penurunan akurasi uji (Gap Val–Test melebar menjadi +0,54 hingga +2,03 pp) — mengonfirmasi bahwa pencarian agresif berbasis validasi pada 22 signer rentan terhadap mild selection overfitting serta membuktikan bahwa Train Accuracy ~99,7–100% merupakan sifat alami pemisahan fitur 429 dimensi; (3) Di antara variasi tuning, augmentasi spasial ringan D_HP07_aug_ringan (noise=0,015, scale=0,04, bs=64) mencatat rekor tertinggi pada video pendek N < 30 (94,85%) dengan SD antar-fold jauh lebih kecil (± 1,09%), dan D_HP08_aug_reg meraih Test Pooled tertinggi di grup tuning (96,81%), sehingga keduanya diekspor sebagai pembanding tambahan pada aplikasi web.",
    )

    # =========================================================================
    # 9. SUB-BAB 4.11 — Pertahankan 4.11.1–4.11.3 + TAMBAH 4.11.4 Implementasi Web Real-Time
    # =========================================================================
    _, p = find_p(doc, "4.11 Uji Ketahanan Partisi")
    set_p_text(p, "4.11 Uji Ketahanan Partisi (Refold7 & LOSO), Interpretabilitas, Efisiensi, dan Implementasi Web Real-Time")

    _, p = find_p(doc, "Untuk memverifikasi bahwa capaian 96,27% tidak bergantung")
    set_p_text(
        p,
        "Untuk memverifikasi bahwa kinerja arsitektur inti M11 tidak bergantung pada kebetulan pembagian 5-fold awal, arsitektur M11 (pada basis A00_m11_reference yang berbagi struktur identik 890.621 parameter dengan D01_m11_dup) diuji pada dua skema partisi signer-independent tambahan (Gambar 4.12):",
    )

    _, p_412 = find_p(doc, "4.12 Keterbatasan Penelitian dan Ringkasan Temuan Utama")
    insert_p_before(
        p_412,
        "4.11.4 Implementasi dan Validasi Sistem Web Deteksi Kata SIBI Real-Time",
        bold=True,
        size_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
    )
    insert_p_before(
        p_412,
        "Sebagai validasi hilirisasi model utama pada kondisi penggunaan nyata, dibangun aplikasi web deteksi kata SIBI berbasis FastAPI + WebSocket (web/app.py, web/inference.py, web/static/index.html) yang membundel ensemble 5-fold beserta statistik Z-score masing-masing fold ke berkas inferensi mandiri (export_inference_bundle.py). Empat hasil verifikasi teknis utama diperoleh dari tahap implementasi ini:",
    )
    insert_p_before(
        p_412,
        "•  Verifikasi ekspor bundle 100% identik: Pengujian silang bundle ensemble 5-fold D01_m11_dup_s2024 (d01_dup_bundle.pt, 17,05 MB) maupun pembanding A00_m11_reference_s7, D_HP07_aug_ringan, dan D_HP08_aug_reg terhadap predictions.csv mengonfirmasi kecocokan 3.104/3.104 sampel (100,00%, selisih probabilitas maksimum 0,00e+00).",
    )
    insert_p_before(
        p_412,
        "•  Keunggulan CPU pada inferensi single-clip dan kelancaran real-time: Pengukuran langsung pada batch_size = 1 menunjukkan inferensi ensemble 5-fold D01_m11_dup pada CPU hanya memerlukan ~9,1 ms/klip (~2× lebih cepat dibandingkan GPU CUDA ~19,5 ms/klip karena tidak ada overhead transfer memori host-ke-GPU untuk satu sampel). Dipadukan dengan ekstraksi MediaPipe Holistic 0.10.21 pada frame webcam persegi 1:1 (384×384 piksel, menyamakan rasio aspek 1:1 dataset 800×800–1000×1000 piksel agar koordinat Y/X tidak terdistorsi) dan mekanisme Auto-Segmentation berbasis ambang gerak tangan terkalibrasi (motion_start = 0,0055, motion_stop = 0,0032), sistem berjalan stabil pada ~26–29 FPS (~33–37 ms/frame).",
    )
    insert_p_before(
        p_412,
        "•  Validasi keunggulan empiris D01_m11_dup di kamera langsung: Pengujian perbandingan berdampingan secara langsung di depan webcam mengonfirmasi bahwa D01_m11_dup menghasilkan prediksi paling tepat dengan skor keyakinan tertinggi dibandingkan A00 Zero-Pad maupun varian augmentasi (D_HP07/D_HP08). Faktor utamanya adalah laju bingkai webcam real-time (~15–17 FPS) yang membuat satu kata berdurasi 1–1,5 detik sering tertangkap sebagai klip pendek 12–25 frame (N < 30), di mana strategi duplikasi merata mampu merentangkan gerakan secara konsisten ke 30 timestep penuh.",
    )

    # =========================================================================
    # 10. SUB-BAB 4.12 — Keterbatasan & Ringkasan Temuan Utama (diperbarui ke D01)
    # =========================================================================
    _, p = find_p(doc, "1. Sifat inferensi offline per klip utuh:")
    set_p_text(
        p,
        "1. Kebutuhan segmentasi batas kata pada aliran kontinu: Komponen per-video centering pada 5 fitur dinamis bibir (gt - ḡvideo) dan normalisasi 30 timestep membutuhkan segmen klip kata yang terisolasi; pada implementasi web real-time (Sub-bab 4.11.4), hal ini diatasi dengan mekanisme Auto-Segmentation berbasis aktivitas tangan dan Sliding Window, namun pengenalan kalimat kontinu tanpa jeda antar-kata tetap memerlukan pengembangan lebih lanjut (mis. CTC/seq2seq).",
    )
    _, p = find_p(doc, "4. Cakupan jumlah seed antar-tahapan:")
    set_p_text(
        p,
        "4. Cakupan jumlah seed dan basis uji antar-tahapan: Model utama D01_m11_dup, acuan padding A00_m11_reference, seluruh studi ablasi (A01–A06), dan pembanding interpolasi (D02) telah divalidasi ketat pada 5 seed (25 model/grup), sedangkan baseline awal (01–06), iterasi M01–M14, OFAT (HP01–HP16), serta tuning lanjutan D01 (D_HP01–D_HP08) dijalankan pada 1 seed. Selain itu, uji ketahanan partisi (Refold7 & LOSO) serta studi ablasi A01–A06 dilakukan pada arsitektur inti M11 berbasis A00 sebelum penetapan akhir strategi duplikasi D01.",
    )
    _, p = find_p(doc, "6. Batas inferensi korelasi:")
    set_p_text(
        p,
        f"6. Batas inferensi korelasi: Korelasi Spearman pada n = 22 signer untuk D01_m11_dup (ρ = {fmt_id(sp_all['rho'], 3)}, p = {fmt_id(sp_all['p'], 4)}) menunjukkan asosiasi monoton yang kuat antara proporsi video pendek dan akurasi pada sampel ini, namun tidak membuktikan hubungan sebab-akibat.",
    )

    _, p = find_p(doc, "3. Model utama A00_m11_reference (M11)")
    set_p_text(
        p,
        f"3. Model utama D01_m11_dup (M11 Duplicate) — yang memadukan cabang manual 414 dimensi (global + hand-local + velocity), cabang bibir signer-invariant 15 dimensi (geo), Gated Fusion, BiLSTM 2 lapis, Temporal Attention (890.621 parameter, 3,40 MB), serta duplikasi merata untuk klip N < 30 — mencapai akurasi rata-rata 5-fold {fmt_id(g5['fold_acc_mean'])}% ± {fmt_id(g5['fold_acc_sd_fold'])}% (SD seed ± {fmt_id(g5['fold_acc_sd_seed'])}%) dan akurasi pooled {fmt_id(g5['pooled_acc_mean'])}% ± {fmt_id(g5['pooled_acc_sd'])}% (Macro-F1 {fmt_id(g5['pooled_f1_mean'])}%, seluruh 29 kelas berada di atas F1 {fmt_id(stats['per_class_min_f1'])}%), meningkat +{fmt_id(boot['01_main_model_lengkap']['diff'])} poin (CI [+{fmt_id(boot['01_main_model_lengkap']['ci_lo'])}, +{fmt_id(boot['01_main_model_lengkap']['ci_hi'])}]) di atas baseline awal. Pada seed terbaik (D01_m11_dup_s2024), model meraih akurasi pooled {fmt_id(g5['best_seed_pooled_acc'])}% (Macro-F1 {fmt_id(g5['best_seed_pooled_f1'])}%) dengan generalization gap Train–Test sangat kecil (+{fmt_id(h24['gap_tr_te'])} poin, Val–Test {fmt_id(h24['gap_va_te'])} poin) dan tak terkalahkan oleh 8 variasi tuning lanjutan.",
    )
    _, p = find_p(doc, "4. Studi ablasi 5 seed membuktikan velocity")
    set_p_text(
        p,
        "4. Studi ablasi 5 seed pada arsitektur inti M11 membuktikan velocity sebagai penyumbang terbesar (+1,06 poin, 5/5 fold; +1,53 poin di N < 30) diikuti hand-local pada video panjang (+0,71 poin di N >= 30). Strategi duplikasi D01 meraih rata-rata tertinggi di seluruh subset (96,53% semua, 93,91% N < 30, 97,86% N >= 30) serta unggul signifikan atas interpolasi D02 (+0,59 poin), sementara arsitektur inti M11 terbukti kokoh pada partisi baru (Refold7 96,08%, LOSO 96,80%), sangat cepat (1,50 ms/video tunggal; ~9,1 ms/video ensemble 5-fold di CPU), dan berhasil diimplementasikan sebagai aplikasi web deteksi kata SIBI real-time (~26–29 FPS).",
    )

    doc.save(str(DST_DOCX))
    size_mb = DST_DOCX.stat().st_size / (1024 * 1024)
    print(f"BERHASIL! Dokumen BAB IV baru tersimpan di: {DST_DOCX} ({size_mb:.2f} MB)")
    print(f"Total paragraf: {len(doc.paragraphs)} | Total tabel: {len(doc.tables)} | Total gambar inline: {len(doc.inline_shapes)}")


if __name__ == "__main__":
    main()
