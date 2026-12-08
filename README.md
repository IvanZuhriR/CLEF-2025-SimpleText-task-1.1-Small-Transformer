# Simplifikasi Kalimat Abstrak Biomedis dengan Transformer Kecil (SelCopyTransformer)

Final Project Deep Learning, Ilmu Komputer, Universitas Gadjah Mada.
Tugas: **CLEF 2025 SimpleText Task 1.1** (simplifikasi teks ilmiah tingkat kalimat).

## Ringkasan

Proyek ini menyederhanakan kalimat dari abstrak biomedis Cochrane agar mudah dibaca orang awam. Model dilatih **dari nol** (tanpa bobot pretrained) dan berukuran sekitar **7,65 juta parameter**.

Untuk setiap kalimat, model melakukan dua hal:

1. **Memilah.** Kepala pemilah memutuskan apakah kalimat dihapus atau dipertahankan.
2. **Menulis ulang.** Decoder menulis ulang kalimat yang dipertahankan dan dapat **menyalin** kata dari kalimat sumber (misalnya nama obat dan angka).

```
kalimat sumber + token posisi <pos1..5>
        │
   Encoder Transformer (3 lapis)
        ├── Kepala pemilah → peluang dihapus > ambang? → ya: keluaran ""
        └── Decoder (3 lapis) + mekanisme salin → beam search → kalimat sederhana
```

## Arsitektur dan pengaturan

| Komponen | Nilai |
|---|---|
| Encoder / decoder | 3 lapis / 3 lapis, pre-norm |
| Dimensi model, head, FFN | 256, 4, 1024 |
| Tokenizer | SentencePiece unigram, kosakata bersama 8.000 |
| Panjang maksimum | 192 token |
| Posisi kalimat | Token `<pos1>` sampai `<pos5>` (kuintil letak kalimat dalam abstrak) |
| Pemilah | Rata-rata keluaran encoder, MLP, peluang hapus; hapus jika peluang > ambang (0,30 sampai 0,70, dipilih pada validasi) |
| Mekanisme salin | Pointer-generator: campuran distribusi kosakata dan perhatian pada sumber |
| Loss | Cross-entropy (label smoothing 0,1) + 1 × BCE pemilah |
| Optimizer | Adam, lr 7e-4, warmup 400 langkah, clipping 1,0 |
| Pelatihan | Batch 64 (maks. 4.096 token), maks. 30 epoch, patience 3, seed 42/43/44 |
| Decoding | Beam search lebar 4, normalisasi panjang, `no_repeat_ngram=3` |

## Skenario eksperimen

| Kode | Pemilah | Salin | Keterangan |
|---|---|---|---|
| B0 | – | – | Baseline tanpa model (salin kalimat sumber) |
| A1 | tidak | tidak | Transformer encoder-decoder biasa |
| A2 | tidak | ya | + mekanisme salin |
| A3 | ya | tidak | + kepala pemilah |
| P | ya | ya | Model lengkap (SelCopyTransformer) |

## Hasil

SARI pada data uji lokal (rata-rata dan simpangan baku tiga seed):

| Skenario | SARI |
|---|---|
| B0 | 13,63 |
| A1 | 39,44 ± 0,43 |
| A2 | 40,24 ± 0,26 |
| A3 | 37,97 ± 0,93 |
| P | 39,55 ± 0,21 |

Catatan: mekanisme salin meningkatkan hasil, sedangkan kepala pemilah tidak memberi peningkatan yang jelas (akurasi pemilah sekitar 0,61, setara dengan menebak kelas mayoritas).

**Hasil resmi Codabench** (model P, seed 42, ambang 0,6): SARI **38,65** pada referensi `simple_original` dan **40,52** pada `simple_auto`. Pengiriman dilakukan setelah CLEF 2025 ditutup, sehingga tidak masuk dalam makalah ikhtisar lab.

## Struktur folder

```
.
├── FinalProject_SimpleText_Task11.ipynb   # seluruh proyek (data, model, pelatihan, evaluasi, keluaran CLEF)
├── data/                                   # data CLEF SimpleText (tidak disertakan)
└── outputs/                                # dibuat otomatis: tokenizer, checkpoint, hasil, runs/
```

## Cara menjalankan

**Google Colab (disarankan)**

1. Pilih `Runtime > Change runtime type > T4 GPU`.
2. Letakkan folder `data/` di `MyDrive/clef25_simpletext/data/`. Jika `data/cochrane-auto` belum ada, notebook mengunduhnya dari GitHub.
3. Jalankan `Runtime > Run all`. Hasil disimpan di `MyDrive/clef25_simpletext/`.
4. Jika sesi terputus, jalankan ulang semua cell. Run yang sudah selesai akan dilewati.

**Kaggle atau komputer sendiri**

Letakkan notebook dan folder `data/` dalam satu folder, lalu jalankan semua cell. Pelatihan di CPU sangat lambat (sekitar 4 menit per epoch).

**Kebutuhan:** Python 3, PyTorch, `sentencepiece`, `easse` (SARI, BLEU, FKGL), `pandas`, `numpy`, `matplotlib`. Notebook memasang `sentencepiece` dan `easse` otomatis jika belum ada.

## Isi notebook

1. Persiapan dan pengaturan
2. Data
3. Tokenizer
4. Menyusun batch
5. Model
6. Fungsi loss
7. Pelatihan
8. Beam search
9. Inferensi dan ambang pemilah
10. Metrik evaluasi
11. Uji kewajaran kode
12. Baseline B0
13. Eksperimen
14. Tabel hasil dan grafik
15. Keluaran format resmi CLEF

## Keterbatasan

- Kepala pemilah mengalami overfitting (loss validasi naik sejak epoch ke-3) dan akurasinya setara kelas mayoritas.
- Sebagian angka pada keluaran tidak ada di kalimat sumber, dan sebagian kalimat bernomor kehilangan angkanya.
- Evaluasi manual belum dilakukan; penilaian memakai metrik otomatis.

## Anggota kelompok

- Ivan Zuhri Ramadhani Syahrial
- Giganius Revo
- Kevin Febriano
- Nicholas Lim
- Chelsea Natasja Jesslyne Sembiring

## Referensi

- CLEF 2025 SimpleText, Task 1.1: https://www.codabench.org/competitions/8400/
- Laporan akhir: lihat `FinalReport_IEEE_final_v2.pdf`.
