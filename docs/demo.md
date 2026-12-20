# Demo statis dan README hasil (20 Des 2026)

## Yang ditetapkan PRD

- Demo web statis berisi kuis 3 tingkat per sifat (D12, 3⁵ = 243 profil), 10 rekomendasi per profil yang dihitung di muka, dan perbandingan baseline vs hybrid. Tidak ada inferensi saat halaman dibuka.
- **D10 dan AC9:** daftar 243 profil dan model adalah turunan Personality 2018. Keduanya **tidak dipublikasikan** sebelum ada izin tertulis GroupLens. Sebelum izin itu ada, demo ditampilkan sebagai **rekaman**.
- **D8:** instrumen kuis adalah TIPI sepuluh butir. Lisensinya harus dicek sebelum demo publik.
- Edge case: sifat yang tidak terisi diberi tingkat tengah, dan aturannya dicatat.
- Aturan data: sitasi Nguyen dkk. 2018 dan Harper & Konstan 2015 di README, tidak komersial, dan tidak mengklaim dukungan UMN/GroupLens.

## Keputusan (Faisa, 20 Des 2026; sebelum kode ditulis)

Faisa: "semua dipakai, dan README dalam bahasa Inggris seperti repo e-commerce".

1. **Bentuk:** satu file HTML dan JS biasa (`demo/index.html`, tanpa framework) yang membaca `profiles.json`. Isinya 243 profil dengan masing-masing 10 film hybrid, plus 10 film popularity, lengkap dengan judul dan genre. Demo dibuka lokal dengan `python -m http.server`.
2. **Kuis:** 10 butir TIPI menghasilkan 5 skor (butir terbalik dihitung balik), lalu dibulatkan ke 3 tingkat dengan batas dan median AC10. Sifat yang dikosongkan masuk tingkat tengah.
3. **Model:** ranker K = 0 beku seed 42 saja. Generator di-fit pada seluruh data latih, sama seperti uji.
4. **Pembanding:** popularity (baseline K = 0), ditampilkan di samping hybrid.
5. **Kejujuran:** halaman memuat kotak hasil berisi AC11 tidak lulus, hybrid vs popularity tidak signifikan setelah Holm, AC4 arah berbeda, dan AC10. Judul tidak mengklaim personalisasi dari kepribadian. SASRec ditulis "tidak disimpulkan".
6. **Publik sekarang:** kode, docs, dan angka agregat. `profiles.json`, file model, dan demo publik ditahan sampai ada izin GroupLens. Sementara itu Faisa merekam demo lokal untuk README.
7. **README:** untuk perekrut, **dalam bahasa Inggris** (menyimpang dari aturan "tulis dalam bahasa Indonesia", disetujui Faisa). Docs tetap bahasa Indonesia. README memuat sitasi dan pernyataan tidak ada dukungan GroupLens/UMN.
8. **Lisensi:** TIPI dan MiniLM dicek sebelum publik dan dicatat tanpa menebak. Remote dan push dilakukan Faisa sendiri, repo privat dulu.
9. **Dependensi dan waktu:** tidak ada dependensi baru. `scripts/build_demo.py` menulis ke `data/processed/demo/` (gitignored), dengan pengaman `verify_frozen`. Ada tes sintetis.

## Penerapan

- `src/personarec/demo.py`: skoring TIPI, tingkat per sifat, 243 vektor profil, tabel tingkat, dan isi `profiles.json`. `tests/test_demo.py` berisi 9 tes sintetis (total 137).
- **Halaman tidak menghitung skor.** Build menulis tabel `level_table[sifat][jawaban butir biasa][jawaban butir terbalik] → tingkat` (indeks 0 = kosong). Halaman hanya mencari di tabel itu, jadi aturan skoring hanya ada di Python dan dites.
- **Profil:** vektor 5 sifat = median tiap tingkat dari 1.431 pengguna latih (`quiz_levels.fit_levels`, sama dengan AC10). Build berhenti jika batas, median, atau ukuran kelompok tidak sama persis dengan `results_ac10_v6.json`.
- **Rekomendasi:** setiap profil diperlakukan sebagai kueri K = 0 tanpa riwayat dan tanpa film yang dikeluarkan, karena pengunjung demo belum merating apa pun. Tetangga kuis dan z-score tetap dari skor kontinu pengguna latih, sama dengan AC10. Kandidatnya top-50 popularity ∪ top-50 kuis, diurutkan oleh `ranker_k0_personality_42.txt`. Popularity = top-10 dari `Popularity` yang di-fit pada data latih, sama untuk semua profil.
- **Data yang dibaca:** rating latih (t < T, pengguna hangat), skor kepribadian pengguna latih, `movies.csv`, embedding D13 (dibutuhkan konstruktor generator, tidak dipakai pada K = 0), dan satu ranker beku. **Data uji tidak dipakai** dan tidak ada pelatihan.
- **Kapan run:** `verify_frozen` butuh working tree bersih, jadi build hanya bisa jalan setelah commit dan izin Faisa. Build deterministik dan bukan evaluasi, jadi tidak ada penanda run-sekali. Perkiraan waktu di bawah 5 menit.
- Film tanpa judul di `movies.csv` (32M) ditampilkan sebagai "title unavailable" dan jumlahnya dicatat di `meta` serta dilaporkan.
- Keluaran: `data/processed/demo/profiles.json` dan salinan `index.html`. Buka dengan `~/venvs/personarec/bin/python -m http.server -d data/processed/demo 8000`.
- **Tidak dicek di browser:** di mesin ini tidak ada browser headless atau Node, dan tidak ada yang dipasang. JS halaman hanya diperiksa dengan membaca kodenya. Faisa perlu mencoba halaman saat membuka demo lokal.

## Rincian yang perlu dicek Faisa sebelum commit

PRD tidak merinci tiga hal berikut. Saya memakai pilihan di bawah, tetapi Faisa yang memutuskan:

1. **Sifat setengah diisi.** Setiap sifat TIPI punya dua butir. Sebuah sifat dihitung "terisi" hanya jika kedua butirnya dijawab. Jika salah satu kosong, sifat itu masuk tingkat tengah. Alternatifnya: memakai satu butir yang dijawab saja.
2. **Bahasa halaman: Inggris.** Alasannya: teks asli TIPI berbahasa Inggris, dan terjemahan Indonesia belum divalidasi. Rekaman demo juga masuk ke README berbahasa Inggris.
3. **Teks butir, skala, dan kunci skoring TIPI belum diverifikasi dari sumber primer.** Isinya ditulis dari Gosling, Rentfrow dan Swann 2003, tetapi belum dicocokkan:
   - butir dibalik: 2, 4, 6, 8, 10 (dihitung 8 − x);
   - pasangan per sifat: extraversion 1/6, agreeableness 7/2, conscientiousness 3/8, emotional stability 9/4, openness 5/10;
   - skor sifat = rata-rata dua butir.
   Kecocokan dengan data cukup kuat: skor di `personality-data.csv` bernilai 1–7 dengan langkah 0,5, sesuai rata-rata dua butir. Tetapi itu tidak membuktikan pemetaan butirnya. Pemetaan harus dicek ke paper atau halaman Gosling sebelum build dipakai untuk rekaman.

## Lisensi (dicek 20 Des 2026)

- **MiniLM** (`sentence-transformers/all-MiniLM-L6-v2`): apache-2.0, dan model dasarnya mit. Lisensi data latih model tidak disebut di model card dan belum diverifikasi per dataset. Rincian di `docs/embedding_d13.md`.
- **TIPI: BELUM TERCEK.** Halaman resmi Gosling (gosling.psy.utexas.edu) tidak bisa dibuka dari mesin ini (timeout, dua kali lewat agen fetch dan sekali lewat curl). Tidak ada ketentuan yang ditebak. Sebelum demo publik (D8), Faisa perlu membuka halaman itu dan mencatat ketentuannya di sini.
- **Personality 2018 dan MovieLens:** mengikuti Aturan data PRD. Izin tertulis GroupLens untuk daftar profil dan model belum tercatat di repo.

## Hasil build

Belum dijalankan.
