# PRD PersonaRec (v8)

Dec 18, 2026 · @faisa

v8: D19 diputuskan (99 negatif, seed 42, dengan batas interpretasi); lima catatan v6 masuk; hash input dicatat; hitungan interval dibetulkan.

19 Des 2026: rating kembar dideduplikasi untuk pelatihan dan evaluasi. Split v6 dan T tidak berubah. Tiga angka evaluasi diperbarui (lihat Hasil pembekuan split). Cara pemilihan acak dan format berkas split dicatat (lihat Split dan Hash berkas input).

Status: protokol evaluasi dibekukan. Dokumen menjadi final setelah Faisa menyetujui v8 dan izin GroupLens sudah dikirim (AC9 bergantung padanya, bukan pelatihan).

PersonaRec adalah sistem rekomendasi film two-stage yang memakai kuis kepribadian untuk pengguna baru. Fase pertama dilatih offline di RTX 5060 dan disajikan sebagai demo statis dengan hasil yang sudah dihitung. Demo publik menunggu izin tertulis dari GroupLens. Semua threshold ditetapkan setelah pengukuran, kecuali AC8 (≤ 80% VRAM tersedia) dan AC11 (interval kepercayaan di atas 0), yang sudah ditulis sebagai ambang tetap.

Proyek ini dikerjakan setelah proyek e-commerce RetailRocket selesai, dengan beban proyek dan latihan fundamental sekitar 15 jam per minggu.

## Problem

Pengguna baru tidak punya riwayat rating, sehingga collaborative filtering hanya bisa memberi daftar populer. PersonaRec menguji apakah kuis kepribadian singkat bisa menggantikan riwayat itu di langkah pertama, dan seberapa besar selisihnya dibanding baseline.

- **Pengguna:** penonton yang baru datang ke demo, mengisi kuis, lalu melihat 10 film.
- **Peninjau portofolio:** rekruter dan hiring manager yang ingin melihat sistem two-stage end-to-end, evaluasi yang jujur per segmen, dan kerja dengan GPU 8 GB.
- **Batas klaim:** hubungan kepribadian dengan selera film adalah hipotesis yang diuji di data Personality 2018, bukan fakta yang diasumsikan.

## Goals dan Non-goals

Tujuan utamanya: model hybrid berbasis kepribadian yang lebih baik dari popularity untuk pengguna baru, dengan selisih yang signifikan secara statistik. Klaim ini hanya berlaku untuk pipeline. Klaim tentang kepribadian diuji lewat placebo (lihat Pembanding).

**Goals**

1. Uji hipotesis “kepribadian memprediksi selera film” di data Personality 2018 sebelum membangun model di atasnya (AC1).
2. Implementasi ulang Lu dan Kan 2023 dengan protokol replikasi yang ditulis di bagian Protokol replikasi (AC4). Angka dibandingkan dengan paper hanya pada level arah temuan.
3. Pipeline two-stage: kandidat multi-sumber (collaborative filtering, kemiripan konten lewat embedding, profil kuis), lalu ranker LightGBM dengan fitur kepribadian.
4. Pemisahan offline GPU dan online CPU: embedding film hanya jalan di RTX 5060. API tidak di-host. Demo memakai hasil yang sudah dihitung.
5. Satu harness evaluasi untuk semua model, split pengguna dengan cutoff waktu global, uji kebocoran dengan pytest, hasil per segmen.
6. Demo web statis: kuis dengan 3 tingkat per sifat (D12), 10 rekomendasi, dan perbandingan baseline vs hybrid. Demo dipublikasikan setelah izin tertulis GroupLens (AC9). Sebelum izin, demo ditampilkan sebagai rekaman.

**Non-goals**

- Inferensi LLM, baik saat pengguna membuka halaman maupun dalam MVP.
- Training ulang streaming atau online learning.
- Target persen relatif terhadap baseline; target berupa angka absolut dengan interval kepercayaan.
- Klaim psikologis tentang pengguna; kepribadian hanya dipakai sebagai fitur.
- Penggunaan komersial, termasuk layanan berbayar, tanpa izin tertulis dari fakultas GroupLens.
- Publikasi model, daftar rekomendasi, split, atau artefak lain yang dihitung dari Personality 2018 tanpa izin tertulis GroupLens.

## Aturan data

Aturan ini berlaku untuk semua pemakaian data di PersonaRec. Aturan 1 sampai 4 sesuai README GroupLens Personality 2018. Aturan 5 sesuai README MovieLens 32M.

1. **Jangan mendistribusikan ulang file datanya.** Jangan unggah `personality-data.csv`, `ratings.csv` (Personality 2018), atau berkas turunan yang memuat userid (termasuk `split_v6_frozen.csv`) ke repositori publik. Masukkan semuanya ke `.gitignore`.
2. **Bukan untuk tujuan komersial.** Portofolio riset pribadi atau demo proyek non-profit aman. Jangan dimonetisasi atau dijadikan layanan berbayar tanpa izin tertulis dari fakultas GroupLens di University of Minnesota.
3. **Cantumkan sitasi wajib untuk Personality 2018.** Sertakan Nguyen, T.T., Maxwell Harper, F., Terveen, L. et al. Inf Syst Front (2018) 20: 1173, https://doi.org/10.1007/s10796-017-9782-y, di `README.md` proyek.
4. **Jangan mengklaim dukungan resmi.** Jangan menulis atau menyiratkan bahwa proyek ini didukung oleh University of Minnesota atau GroupLens Research Group.
5. **Cantumkan sitasi wajib untuk MovieLens 32M.** Sertakan F. Maxwell Harper dan Joseph A. Konstan, 2015, “The MovieLens Datasets: History and Context”, ACM TiiS 5(4), https://doi.org/10.1145/2827872, di `README.md` proyek. README 32M mengizinkan penelitian dan distribusi ulang dengan syarat yang sama, dan melarang penggunaan komersial tanpa izin fakultas GroupLens.

## Label dan fitur

- **Label relevansi:** kolom `is_personalized` dan `enjoy_watching` tidak dipakai sebagai label. Daftar 12 film di survei dimanipulasi (serendipity, popularitas, keragaman), sehingga kedua kolom itu mengukur respons terhadap daftar eksperimen, bukan selera.
- **Fitur yang dilarang:** kolom `predicted_rating_x` tidak dipakai sebagai fitur. Nilai itu berasal dari sistem yang dipakai saat survei, bukan dari model PersonaRec.
- **Metadata film dari 32M (D13, D14):** hanya `movies.csv` (genre dan judul) dan `tags.csv`. Rating 32M tidak masuk pelatihan, evaluasi, maupun fitur apa pun. Tag hanya boleh dipakai jika timestamp-nya sebelum T.

## Data dan sumber

Personality 2018 adalah satu-satunya data di sini yang memasangkan skor kepribadian dengan rating film, jadi data itu menjadi inti evaluasi. MovieLens 32M dipakai untuk metadata film.

| Sumber | Isi | Ukuran (hasil pengecekan) | Ketentuan pemakaian |
| --- | --- | --- | --- |
| [Personality 2018](https://files.grouplens.org/datasets/personality-isf2018/README.txt) | Skor lima sifat skala 1–7, kuis TIPI sepuluh butir, 12 film dengan respons survei (terpisah dari rating), dan rating 0,5–5 dengan timestamp | 1.834 baris di file kepribadian, 1.820 pengguna unik setelah duplikat dihapus, 1.819 lolos ambang ≥ 15 rating. 1.028.751 rating, 35.196 film unik (dihitung dari `ratings.csv`). Rentang timestamp 1997-09-17 sampai 2019-01-25 | Riset saja; wajib sitasi; tidak boleh didistribusikan ulang; komersial perlu izin GroupLens |
| [MovieLens 32M](https://grouplens.org/datasets/movielens/) (README diperiksa 18 Des 2026) | `movies.csv` dan `tags.csv` untuk metadata; `links.csv` tidak dipakai | 87.585 film; rentang 1995-01-09 sampai 2023-10-12. `movies.csv` diperiksa: 32.902 dari 35.196 movieId Personality 2018 ada di sini | Riset boleh; distribusi ulang dengan syarat sama; komersial perlu izin GroupLens; sitasi wajib (Aturan 5) |
| TMDB API \[pasca-MVP\] | Sinopsis film | Tidak dipakai di MVP (D13) | Belum dicek |

**Data di luar MVP:** dataset kepribadian lain belum dievaluasi dan tidak dipakai di MVP. Rating MovieLens 32M tidak dipakai (lihat Label dan fitur).

**Hash berkas input** (dihitung 18 Des 2026, SHA-256, dicatat juga di `split_v6_meta.json`):

- `ratings.csv` (Personality 2018): `cd40bfe697aa6051f2184be2b28fe679a5f44aa5122e7e6d1a28a582ff8e3ddf`
- `personality-data.csv`: `fe80b236b114ced34aff704f22e9adac20fe41cf947d357208456f40950f14f3`
- `movies.csv` (32M): `b37ca1abc7798de741138ed252b62f69f7e37c84b8a8fab1b82d409b4c6c5cc2`
- `tags.csv` (32M): `c52e458a89b9deee410f50813e7a64491fbe92a6f07b5c4b58e64c0b3cc95b89`
- `split_v6_frozen.csv`: `cff0a085c56e500c0d72b7b4be1734b3d45ecf3d341641caf08d7d6d567aef65`
  - Format berkas (dicatat 19 Des 2026): kolom `userid,segment`, label `cold`/`warm`, baris `cold` dulu lalu `warm`, masing-masing diurutkan menurut userid, tanpa index, akhir baris `\n`, UTF-8.

Split bisa dicek ulang dengan membandingkan hash ini. Jika salah satu berubah, split harus dibuat ulang dan PRD diperbarui.

**Paper acuan**

- **Lu dan Kan 2023** (arXiv 2303.05039, IRS@WSDM'23): acuan replikasi utama (D2). Penulisnya terverifikasi. Subset yang dipakai adalah 678 pengguna dengan filter yang tidak dijelaskan. Jumlah film dan rating di paper belum diverifikasi. Klaim peningkatan kecil dan klaim per sifat belum terverifikasi. Protokol split dan sampling negatif tidak dijelaskan, dan kode tidak dirilis.
- **Karumur, Nguyen, dan Konstan 2018** (Information Systems Frontiers 20(6), hlm. 1241–1265, DOI 10.1007/s10796-017-9800-0): analisis 1.840 pengguna MovieLens dengan skor Big Five. Terverifikasi dari abstrak. Dasar uji AC1.
- **Nguyen, Maxwell Harper, Terveen, dan Konstan 2018** (Information Systems Frontiers 20(6), hlm. 1173–1189, DOI 10.1007/s10796-017-9782-y): paper asal dataset Personality 2018. Sitasi dan DOI terverifikasi. Kuis TIPI sepuluh butir belum diverifikasi dari paper. Klaim “lebih dari 1.800 pengguna selama 6 bulan” belum terverifikasi.
- **Krichene dan Rendle 2020** (“On Sampled Metrics for Item Recommendation”, KDD ‘20, hlm. 1748–1757, DOI 10.1145/3394486.3403226): menunjukkan bahwa metrik dengan negatif sampel bisa tidak konsisten dengan metrik penuh, sehingga urutan model bisa berbeda. Sitasi dan DOI terverifikasi. Dasar batas interpretasi protokol replikasi (D19).
- **Quispe Palomino dkk. 2026** (ACM SAC): opsional, hanya jika teks penuhnya bisa dibaca dan datasetnya terbukti memuat skor kepribadian. Belum terverifikasi; DOI-nya juga belum dicek.
- **Fernández-Tobías dkk. 2016** dan **MovieOcean 2022**: rujukan ide saja, tidak direplikasi.

## Split dan titik prediksi (dibekukan di v6, dicatat di v8)

Semua split dibuat sekali, dibekukan sebelum model apa pun dilatih, dan nilainya dicatat di PRD. Split final disimpan sebagai `split_v6_frozen.csv` (userid dan segmen) dan `split_v6_meta.json` (T, seed, hash input). Kedua berkas memuat data turunan dan tidak dipublikasikan (Aturan 1).

1. **Split pengguna dulu.** 364 pengguna cold start dan 1.455 pengguna hangat, dari 1.819 yang lolos ambang ≥ 15 rating, dipilih acak dengan seed 42. Rating pengguna cold start tidak masuk ke pelatihan apa pun: CF, ranker, maupun model kepribadian.
   - **Cara pemilihan (dicatat 19 Des 2026):** userid eligible diurutkan menaik, lalu `np.random.default_rng(42).choice(1819, 364, replace=False)` memberi indeks pengguna cold start. Cara ini tidak tertulis di v6. Cara ini direkonstruksi pada 19 Des 2026: dari 30 kombinasi generator dan urutan userid, hanya cara ini yang mereproduksi T dan semua angka di tabel pembekuan. Hash `split_v6_frozen.csv` hasil rekonstruksi sama dengan hash yang tercatat (`cff0a085…`).
2. **Urutan rating.** Rating diurutkan menaik dengan `(timestamp, movieId)`. Ini memutus seri pada 6% rating yang berbagi pasangan pengguna dan detik yang sama. Urutan ini dipakai untuk semua split, konteks, dan uji.
3. **Cutoff global T untuk pengguna hangat.** T = kuantil 80% dari timestamp semua rating pengguna hangat = **2015-10-03 16:28:17**. T dihitung sekali dari timestamp saja, tanpa membaca nilai rating dan tanpa output model. Catatan: T membaca timestamp rating yang nanti menjadi uji. Ini pilihan desain dan dicatat sebagai keterbatasan kecil.
   - Latih: rating pengguna hangat yang urutannya sebelum T.
   - Uji: 5 rating terakhir dalam urutan itu yang timestamp-nya ≥ T.
   - Pengguna hangat wajib punya minimal satu rating latih.
4. **Pengguna cold start, K = 0.** Model hanya melihat skor kepribadian. Uji memakai 5 rating terakhir, sama dengan segmen hangat.
5. **Pengguna cold start, K = 5.** Konteks adalah 5 rating pertama berdasarkan urutan. Uji adalah 5 rating terakhir. Kedua set tidak tumpang tindih. Konteks ini tidak masuk pelatihan. Model harus membangun representasi dari 5 rating itu tanpa melihat rating pengguna lain.
6. **Kandidat evaluasi.** Untuk setiap pengguna, kandidat adalah semua film kecuali film yang sudah diberi rating pengguna itu di luar 5 uji. Film yang dirating di luar 5 uji tidak dihitung sebagai tidak relevan, dan tidak masuk daftar rekomendasi. Aturan ini berlaku untuk K = 0, K = 5, dan pengguna hangat. Untuk K = 0, penyaringan ini memakai rating lain pengguna hanya di tahap evaluasi. Model tidak melihatnya saat memberi skor.
7. **Model kepribadian** hanya dilatih pada pengguna latih.
8. **Pytest:** tidak ada rating pengguna uji atau pengguna cold start yang masuk fitting mana pun. Tidak ada rating pengguna hangat dengan timestamp ≥ T di data latih. Urutan `(timestamp, movieId)` menghasilkan split yang sama setiap dijalankan.

**Keterbatasan split cold start: data latih lebih baru dari sebagian waktu uji.** Dari 1.820 baris uji cold start, 1.276 (70%) punya timestamp ≥ T, dan 544 (30%) punya timestamp < T. Untuk 544 baris itu, data latih hangat (yang berakhir di T) berisi rating yang lebih baru daripada waktu rating uji. Model dengan demikian belajar dari masa depan relatif terhadap baris uji itu. Ini bias ke arah model yang diuntungkan, terutama popularity dan CF. Dicatat sebagai keterbatasan utama cold start. Sebagai sensitivitas (eksploratif, bukan bagian AC11), hasil cold start dilaporkan juga dengan dua bagian: baris uji sebelum T dan sesudah T.

**Film tanpa pemetaan ke 32M (D14).** 2.294 movieId Personality 2018 (1,71% rating, 17.604 rating, 7.518 di antaranya bernilai ≥ 4) tidak ada di `movies.csv` 32M. Film ini tetap dipakai sebagai item: CF dan popularity dilatih dari rating Personality 2018, jadi film ini bisa menjadi kandidat CF. Film ini tidak punya embedding konten. Jumlah rating dan relevansinya dilaporkan. Dugaan penyebab: 32M hanya memuat film yang punya minimal satu rating atau tag. Dugaan ini belum dibuktikan.

**Film hanya tag (D13).** Film dengan genre `(no genres listed)` dan tag sebelum T dipakai untuk embedding dari tag. Film tanpa tag sebelum T keluar dari kandidat konten, dan tetap bisa dijangkau lewat CF.

## Hasil pembekuan split (seed 42, T = 2015-10-03 16:28:17)

| Keterangan | Nilai |
| --- | --- |
| Pengguna eligible (≥ 15 rating) | 1.819 |
| Pengguna cold start | 364 |
| Pengguna hangat | 1.455 |
| Pengguna hangat tanpa rating ≥ T (dikeluarkan dari uji) | 401 (1.455 − 1.054) |
| Pengguna hangat dengan rating ≥ T | 1.054 |
| Di antaranya, punya riwayat latih (24 dikeluarkan) | 1.030 |
| Pengguna hangat, eligible (semua item) | 869 (868 tanpa deduplikasi) |
| Pengguna hangat, eligible (item terlihat) | 667 |
| Pengguna cold start, eligible (semua item) | 324 |
| Pengguna cold start, eligible (item terlihat) | 274 |
| Baris uji cold start | 1.820 (1.276 setelah T, 544 sebelum T) |
| Baris uji cold start tidak terlihat di latih | 489 (26,9%); 488 tanpa deduplikasi |
| Baris uji hangat | 4.941 |
| Baris uji hangat tidak terlihat di latih | 1.944 (39,3%); 1.940 tanpa deduplikasi |

**Deduplikasi rating (diputuskan 19 Des 2026).** Untuk pelatihan dan evaluasi, rating dideduplikasi menjadi satu baris per (userid, movieId). Split v6 (pengguna dan T) tetap dibuat dari rating mentah dan tidak berubah: hash `split_v6_frozen.csv` tetap sama, dan T dibaca dari `split_v6_meta.json` tanpa dihitung ulang. Jika T dihitung ulang setelah deduplikasi, T bergeser ke 2015-10-04 11:17:04, jadi hitung ulang tidak dilakukan. Angka resmi untuk evaluasi adalah versi dengan deduplikasi. Tiga angka berubah dari v8: pengguna hangat eligible (semua item) 868 → 869, baris uji cold start tidak terlihat 488 → 489, dan baris uji hangat tidak terlihat 1.940 → 1.944. Ketiganya hanya berasal dari 7 pengguna yang punya rating kembar. Angka lain di tabel ini tetap.

Jumlah 869 pada segmen hangat (868 tanpa deduplikasi) masih berada dalam rentang 867–891 dari simulasi sebelumnya.

## Metrik

**Metrik utama: NDCG@10**, dilaporkan per segmen dengan interval kepercayaan paired bootstrap.

**Metrik sekunder:** Recall@10, HR@10, MAP@10; HR@10 dan NDCG pada K 3, 5, 10 untuk dibandingkan dengan Lu dan Kan 2023; recall kandidat per sumber; catalog coverage dan porsi long-tail; kehilangan kualitas akibat pembulatan 3 tingkat (AC10).

**Definisi relevansi (Q4):** film relevan jika rating ≥ 4,0. Definisi ini dipakai untuk eligibility, Recall, dan HR. Pada semua segmen, relevansi dihitung di antara 5 rating uji terakhir. NDCG memakai rating sebagai gain.

**Eligibility:**

- Cold start (K = 0 dan K = 5): minimal 15 rating, dan minimal satu item relevan di 5 uji terakhir.
- Pengguna hangat: minimal satu rating latih, minimal satu rating uji dengan timestamp ≥ T, dan minimal satu item relevan di uji.

**Dua versi eligibility (18 Des 2026):** metrik dihitung dua kali, dengan semua item dan hanya dengan item yang terlihat di data latih. Kedua versi dilaporkan dengan jumlah pengguna masing-masing, dan model hanya dibandingkan di populasi yang sama. Aturan ini berlaku di semua segmen.

- **Item tidak terlihat** didefinisikan sebagai film yang tidak punya rating di data latih, yaitu rating pengguna hangat dengan timestamp < T. Film ini tidak punya sinyal CF atau popularity.
- Rincian keputusan ada di bagian Pembanding.

**Segmen**

- **Cold start, K = 0:** model hanya melihat skor kepribadian. Definisi “pengguna baru” yang ketat untuk AC2.
- **Cold start, K = 5:** model melihat 5 rating pertama. Kondisi setelah pengguna memberi beberapa rating.
- **Pengguna hangat:** uji pada 5 rating terakhir sejak T.

**Placebo (Q8, diperbarui 18 Des 2026):** permutasi skor kepribadian antar pengguna, dibuat sekali per seed, lalu dipakai di latih dan di inferensi untuk semua pengguna: cold start K = 0, cold start K = 5, dan pengguna hangat. Jumlah seed sama dengan model utama.

**System:** waktu inferensi per permintaan di CPU lokal, RSS memori proses, puncak VRAM per tahap offline dibandingkan dengan VRAM yang benar-benar tersedia (AC8), ukuran artefak.

## Protokol replikasi (AC4)

Protokol ini dipakai hanya untuk AC4, yaitu implementasi ulang Lu dan Kan 2023. Protokol ini dan uji utama PersonaRec tidak dicampur, dan angkanya tidak dibandingkan langsung.

Paper Lu dan Kan tidak menjelaskan protokol split dan sampling negatif, dan kodenya tidak dirilis. Karena itu protokol di bawah ini adalah asumsi kami, dicatat sebagai asumsi:

- **Populasi:** 1.819 pengguna penuh, bukan subset 678 pengguna.
- **Split:** leave-last-out per pengguna. Satu rating terakhir menurut `(timestamp, movieId)` menjadi uji, sisanya latih.
- **Negatif (D19, diputuskan 18 Des 2026):** untuk setiap uji, 99 film negatif diambil acak dari film yang tidak dirating pengguna itu, dengan seed 42. Jadi setiap kandidat uji berisi 1 film relevan dan 99 negatif.
- **Metrik:** HR@10 dan NDCG@10, dengan HR dan NDCG pada K 3, 5, 10 sebagai pembanding ke Lu dan Kan.
- **Pembanding:** kepribadian (dengan skor asli) vs placebo permutasi. Arah temuan dinilai dari selisih ini.
- **Batas interpretasi.** Metrik dengan negatif sampel bisa tidak konsisten dengan metrik penuh, dan urutan model bisa berbeda (Krichene dan Rendle 2020). Karena itu hasil protokol ini hanya dipakai untuk menilai arah temuan AC4. Angkanya tidak dipakai untuk AC11 atau klaim absolut.

## Constraints

Batas terketat adalah waktu (sekitar 15 jam per minggu) dan VRAM.

| Batasan | Nilai | Dampak |
| --- | --- | --- |
| Waktu | Sekitar 15 jam per minggu untuk proyek dan latihan fundamental (05.00 sampai 06.00 dan 19.00 sampai 22.00 hari kerja, Minggu) | Lingkup dipotong per fase; LLM di luar MVP |
| GPU | RTX 5060 Laptop, 8 GB VRAM nominal. Kapasitas yang tersedia untuk CUDA belum diukur | Satu tahap per proses; ukur dulu VRAM yang tersedia |
| Laptop | ASUS TUF A16, Windows 11 + WSL Ubuntu 24.04 | Kode dan data di WSL; Windows dan Linux dipisah |
| Dependensi | Seminimal mungkin, didokumentasikan | Setiap paket baru dicatat alasannya |
| Lisensi data | Personality 2018 untuk riset, tidak boleh didistribusikan ulang. MovieLens 32M untuk riset, dengan sitasi | Data mentah tidak masuk repo; artefak turunan tidak dipublikasikan tanpa izin |
| Hosting | Hugging Face Spaces: Gradio dan Docker butuh paket berbayar dan Space statis gratis (belum dicek). Harga CPU Basic belum dicek ulang | API tidak di-host; demo statis (D9) |

## Acceptance criteria

| ID | Kriteria | Threshold |
| --- | --- | --- |
| AC1 | Uji hipotesis kepribadian vs selera film di Personality 2018 selesai dan hasilnya dicatat, positif atau negatif. Uji ini berdiri sendiri, dilakukan langsung di data dengan normalisasi bias rating per pengguna, sebelum model dibangun | Tidak ada angka; hasil wajib ditulis |
| AC2 | Model hybrid lebih baik dari popularity pada NDCG@10 untuk cold start, K = 0 dan K = 5. Ini klaim pipeline, bukan bukti tentang kepribadian. Risiko: dengan sekitar 324 pengguna, interval bisa memuat 0 walaupun efeknya nyata; hasil dilaporkan apa adanya beserta lebar interval. Recall@10 dilaporkan sebagai sekunder. Hasil cold start dilaporkan juga per bagian baris uji sebelum dan sesudah T | Interval kepercayaan selisih di atas 0; besar selisih belum diputuskan |
| AC3 | Untuk pengguna hangat, model hybrid dibandingkan dengan ItemKNN dan SASRec dari skripsi | Belum diputuskan, ditetapkan setelah pengukuran |
| AC4 | Implementasi ulang Lu dan Kan 2023 (protokol replikasi di atas, dengan 99 negatif) menghasilkan arah temuan yang sama: kepribadian lebih baik dari placebo permutasi. Hanya untuk arah temuan, bukan angka absolut | Toleransi terhadap angka paper belum diputuskan; protokol yang diasumsikan dicatat |
| AC5 | Uji kebocoran pytest lulus: tidak ada rating pengguna cold start atau uji di fitting mana pun; tidak ada rating pengguna hangat dengan timestamp ≥ T di data latih; tidak ada rating 32M dalam pelatihan; tidak ada tag ≥ T dalam embedding; tidak ada fitur dari setelah titik prediksi; urutan `(timestamp, movieId)` deterministik; mode tanpa kepribadian tidak memuat fitur atau skor generator kuis; hash input cocok dengan `split_v6_meta.json` | Semua tes lulus di CI |
| AC6 | Recall kandidat per segmen | Belum diputuskan, ditetapkan setelah pengukuran |
| AC7 | Waktu inferensi per permintaan di CPU lokal | Belum diputuskan, ditetapkan setelah pengukuran |
| AC8 | Puncak VRAM setiap tahap offline dibandingkan dengan VRAM yang benar-benar tersedia, diukur dulu | Puncak ≤ 80% dari VRAM tersedia |
| AC9 | Demo publik bisa dibuka dan direproduksi dari README | Setelah izin tertulis GroupLens. Sebelum itu, demo ditampilkan sebagai rekaman |
| AC10 | Kehilangan kualitas akibat pembulatan 3 tingkat dibanding skor kontinu, pada NDCG@10 untuk pengguna cold start | Ambang belum diputuskan, ditetapkan setelah pengukuran. Jika kehilangan besar, pindah ke 5 tingkat (D12) |
| AC11 | **Uji utama PersonaRec:** hybrid vs hybrid-placebo, cold start K = 0, versi semua item, metrik NDCG@10 saja, protokol PersonaRec (bukan replikasi) | Interval kepercayaan 95% selisih per pengguna (bootstrap berpasangan) di atas 0. Satu-satunya uji yang didaftarkan sebelum model dilatih |

## Pembanding dan keputusan evaluasi (18 Desember 2026)

Keputusan ini diambil Faisa pada 18 Desember 2026 dalam dua tahap. Sebelum split dibekukan di v6: dua versi eligibility, tiga pembanding, placebo saat inferensi, mode tanpa kepribadian, dan uji utama hybrid vs placebo. Setelah v6: NDCG@10 sebagai satu-satunya metrik uji utama dan pemisahan AC4 dari AC11 (v7), serta D19 (v8). Semua keputusan ini diambil sebelum model apa pun dilatih. Sebagian statistik split (jumlah item tidak terlihat, jumlah pengguna eligible) sudah dihitung dan dilihat sebelum keputusan ini. Hasil model belum dilihat.

**Item yang tidak terlihat di data latih**

- Persentase item tidak terlihat dilaporkan per segmen.
- Metrik dihitung dua kali: dengan semua item, dan hanya dengan item yang terlihat di data latih.
- Versi “item terlihat” menguji kemampuan CF dan popularity, sedangkan versi “semua item” juga menguji kemampuan embedding konten. Angkanya tidak dibandingkan langsung karena populasinya berbeda.
- Aturan yang sama berlaku di semua segmen. Porsi item tidak terlihat di segmen hangat (39,3%) lebih tinggi karena uji hangat selalu sesudah T, sedangkan latih hanya sebelum T. Itu sifat desain.

**Pembanding**

- **Hybrid vs hybrid-placebo:** apakah isi skor kepribadian berguna, dibanding skor acak yang berbentuk sama. Semua komponen sama, hanya skor kepribadian yang dipermutasi. Ini pembanding yang tepat untuk klaim kepribadian.
- **Hybrid vs hybrid tanpa kepribadian:** apakah fitur kepribadian menambah sesuatu dalam pipeline. Mode ini harus bersih dari semua jalur: fitur ranker dan generator kandidat dari profil kuis dibuang. Untuk K = 0, kandidatnya tinggal popularity dan kemiripan konten. Untuk K = 5, kandidat CF tetap dipakai dari 5 rating konteks, karena itu bukan informasi kepribadian. Tes kode memastikan fitur dan skor generator kuis nol atau absen saat mode ini aktif.
- **Hybrid vs popularity:** apakah pipeline secara keseluruhan lebih baik. Klaim ini tidak boleh dipakai sebagai bukti tentang kepribadian, karena hybrid dan popularity berbeda di banyak komponen sekaligus.

**Uji utama dan uji pendukung**

- **Uji utama (AC11):** hybrid vs hybrid-placebo, cold start K = 0, versi semua item, NDCG@10 saja. Didaftarkan sebelum model dilatih.
- **Pendukung:** 3 pembanding × 3 segmen × 2 versi eligibility = 18 interval NDCG@10. Satu di antaranya AC11. 17 sisanya eksploratif. Recall@10 dan HR@10 dilaporkan sebagai interval eksploratif tambahan, dan ikut dalam koreksi berganda. Koreksi berganda (misalnya Holm) berlaku untuk semua interval eksploratif. Yang tidak dipilih tidak boleh dijadikan klaim utama belakangan.
- **AC1 berdiri sendiri.** Hasilnya wajib ditulis apa pun hasil AC11. Kalau AC1 negatif tetapi AC11 positif, itu dilaporkan sebagai ketegangan, bukan disembunyikan.
- **AC4 terpisah dari AC11.** AC4 memakai protokol replikasi Lu dan Kan, bukan protokol PersonaRec.

**Interpretasi.** Jika hybrid mengalahkan popularity, tetapi selisih hybrid vs placebo tidak signifikan, maka keunggulannya berasal dari pipeline, bukan dari kepribadian. Interpretasi ini ditulis eksplisit saat hasil dilaporkan.

**Ukuran segmen dan AC2.** Dengan 324 pengguna, interval kepercayaan selisih bisa tetap memuat 0 walaupun efeknya nyata, terutama karena Lu dan Kan melaporkan peningkatan kecil. Ini dicatat sebagai risiko AC2, bukan alasan mengubah split. Jika selisih belum signifikan, hasil dilaporkan apa adanya beserta lebar interval, tanpa mengubah aturan evaluasi setelah melihat hasil.

## Arsitektur ringkas

Semua yang butuh GPU berjalan sekali di laptop dan menghasilkan file artefak.

**Offline, di RTX 5060 8 GB (satu tahap per proses, VRAM dikosongkan di antara tahap)**

1. Siapkan data: himpunan analisis 1.819 pengguna, gabungkan rating, skor kepribadian, dan metadata film (32M `movies.csv` dan `tags.csv` yang sudah dipotong di T), lalu terapkan split di atas.
2. Embedding film dari genre dan tag (D13). Sinopsis TMDB tidak dipakai di MVP. Film tanpa pemetaan ke 32M tetap item, tanpa embedding konten (D14).
3. Generator kandidat: collaborative filtering (misalnya ItemKNN), kemiripan konten lewat FAISS, dan kandidat dari profil kuis.
4. Ranker: LightGBM LambdaRank dengan fitur skor kandidat, fitur film, dan lima skor kepribadian. Kode ranker RetailRocket dipakai ulang.

**Pasca-MVP:** pengayaan LLM (D3), profil teks kuis (D4), LLM sebagai reranker (D5), penjelasan per rekomendasi (D6), Two-Tower (D7, ditutup sebagai pasca-MVP), dan sinopsis TMDB (D13).

**Demo (CPU, statis)**

1. Pengguna mengisi kuis. Setiap sifat dibulatkan ke 3 tingkat (D12), sehingga ada 3⁵ = 243 profil.
2. Setiap profil punya daftar 10 film yang sudah dihitung di muka.
3. Halaman menampilkan 10 film, dengan perbandingan baseline vs hybrid. Tidak ada inferensi saat halaman dibuka.

Daftar 243 profil dan model adalah turunan dari Personality 2018. Keduanya hanya dipublikasikan setelah izin tertulis GroupLens.

## Tahap LLM (pasca-MVP)

Keputusan Faisa, 21 Des 2026, berdasarkan pengukuran di `docs/llm_rerank_feasibility.md` (angka ringkas di `docs/bench_qwen35_2b.json`):

- **Model:** Qwen/Qwen3.5-2B rev `15852e8c16360a2fea060d615a32b45270f8a8fc`, bf16, bagian teks saja, non-thinking, lokal di RTX 5060 (Linux/WSL2). Tidak ada paket baru (`fla`, `causal_conv1d`, `kernels`, `accelerate` tidak dipasang).
- **Mode B:** reranker top-20 memakai skor satu forward pass, yaitu logit token label kandidat di posisi terakhir. Tidak ada generate.
- **Seed 42–46,** sama dengan model utama. LLM-nya deterministik (greedy, tanpa sampling), sehingga variasi antar seed hanya berasal dari top-20 ranker dan permutasi placebo di hulu.
- **Ukuran batch dibekukan di 4.** Top-1 berbeda 3–7% antara batch 1 dan batch 2/4/8 (padding kiri, bf16), jadi ukuran batch adalah bagian dari konfigurasi.
- **Tanpa cache** untuk saat ini. Perkiraan waktu sekitar 1,5 menit per seed untuk 1.092 prompt.
- **Mode A (generate listwise) tidak dipakai.** Sampel yang tersimpan hanya menyalin urutan masukan dan 13–17% keluarannya tidak valid. Ini dicatat sebagai keterbatasan.
- **Syarat lingkungan (Windows):** RAM Windows harus cukup longgar (Docker Desktop ditutup, Available ≥ 3 GB). Kalau tidak, alokasi CUDA di WSL2 gagal jauh di bawah VRAM yang tersedia.
- **Desain diputuskan (Faisa, 21 Des 2026: "Setuju semua", butir 1–7 di `docs/llm_rerank_feasibility.md`):**
  - Kandidat diurutkan menurut peringkat hybrid.
  - Skor memakai LLM murni (log-softmax atas 20 label). Seri dipecah dengan peringkat hybrid.
  - Ada placebo LLM per seed (sifat dipermutasi di prompt).
  - Manifest beku `configs/llm_rerank_frozen.json`.
  - Guard: run sekali, offline, preflight CUDA ≥ 5 GiB, reproduksi NDCG hybrid persis, 10 film unik, konteks tanpa target.
  - Urutan kerja: tes unit → smoke 30 pengguna V → validasi V (241) → pembekuan dan commit → uji sekali.
- **Uji tahap LLM (didaftarkan sebelum validasi):** LLM-rerank − hybrid, cold start K = 5, semua item, NDCG@10, rata-rata per pengguna atas seed 42–46, bootstrap berpasangan 10.000 kali (seed 42), interval 95%. Lulus jika batas bawah > 0.
  - Eksploratif dengan Holm: K = 5 LLM − LLM-placebo; K = 0 LLM − hybrid; K = 0 LLM − LLM-placebo.
  - Uji tetap dijalankan apa pun hasil validasi. Validasi tidak dipakai untuk menyetel opsi.
- **Perubahan skor (Faisa, 21 Des 2026: "Pilih 3"), dibuat sebelum ada angka NDCG:**
  - Smoke test skor listwise A–T menunjukkan bias posisi kuat. Label teratas selalu A–E (A saja 53%), dan setelah urutan kandidat dibalik, film teratas tidak pernah sama (0 dari 30).
  - Skor diganti menjadi **pointwise ya/tidak**: satu prompt pendek per film (sifat, konteks K = 5, satu kandidat), dan skornya log P("Yes") yang dinormalisasi atas {Yes, No}. Jadi ada 20 prompt per pengguna.
  - Bagian lain tidak berubah: urutan dan pemecah seri hybrid, placebo LLM, batch 4, seed 42–46, uji yang didaftarkan, dan guard.
- **Logit Yes/No dalam fp32 (Faisa, 21 Des 2026: "Pilih 2"), dibuat sebelum ada angka NDCG:** dua logit Yes/No = hidden state terakhir × baris bobot Yes/No dalam float32, sisa model tetap bf16. Alasannya: dengan logit bf16 hanya 5,8 dari 20 skor per pengguna yang berbeda. Smoke fp32 menghasilkan 20 dari 20 tanpa biaya kecepatan atau VRAM.
- **Validasi (21 Des 2026, V, K = 5, n = 241, NDCG@10):** LLM − hybrid −0,0053 [−0,0165, +0,0061]; LLM − LLM-placebo +0,0004 [−0,0016, +0,0023]. Recall relevan di top-20 hybrid sekitar 0,12. Manifest `configs/llm_rerank_frozen.json` sudah ditulis. Uji tetap dijalankan sesuai pendaftaran, setelah commit dan izin terpisah.
- **Uji tahap LLM (21 Des 2026, run tunggal setelah commit `feadcf7`): TIDAK LULUS.**
  - LLM-rerank − hybrid, K = 5, semua item, NDCG@10, n = 324: −0,0104 [−0,0178, −0,0033] (LLM 0,0243 vs hybrid 0,0346). LLM signifikan lebih buruk.
  - Eksploratif (Holm): K = 0 LLM − hybrid −0,0113 [−0,0192, −0,0038], p_Holm 0,010. LLM − LLM-placebo tidak signifikan (K = 5 −0,0008; K = 0 −0,0007).
  - Kesimpulan: dengan Qwen3.5-2B, skor pointwise, dan prompt ini, rerank LLM tidak menambah nilai dan kepribadian di prompt tidak berpengaruh. Rincian di `docs/llm_rerank_feasibility.md`.

## Diagnosis recall kandidat dan ranker (pasca-uji, ditutup)

Faisa, 22 Des 2026 ("nomer 4", "1 lalu 2", "Pilih 1"). Hanya data V, tanpa data uji dan tanpa perubahan kode repo. Rincian di `docs/candidate_recall.md`.

- Pool kandidat (50 per sumber) memuat 24–29% film relevan, tetapi top-20 ranker hanya setara popularity top-20: K = 0 0,119 vs 0,110; K = 5 0,118 vs 0,110; hangat 0,090 vs 0,095.
- Ranker K = 0 berhenti di iterasi 2, 7, 42, 4, 3. Gain didominasi fitur popularitas dan film; porsi fitur sifat 14–20%.
- ItemKNN k 100/200 tidak menaikkan recall pool gabungan (K = 5 0,287 → 0,281/0,280; hangat turun ke sekitar 0,24).
- **Keputusan:** fase ditutup tanpa kode baru; temuan dicatat sebagai keterbatasan di README. Perbaikan apa pun di masa depan butuh uji baru yang didaftarkan terpisah; data uji sudah dipakai dua kali.

## Edge cases

- **Pengguna cold start tanpa rating (K = 0):** hanya skor kuis; kandidat dari profil kuis dan popularity.
- **Pengguna dengan kurang dari 15 rating:** dikeluarkan dari evaluasi. Saat ini 1 pengguna (2 rating).
- **Pengguna hangat tanpa rating ≥ T, tanpa rating latih, atau tanpa item relevan di uji:** dikeluarkan dari metrik relevansi, jumlahnya dilaporkan (401 tanpa rating ≥ T, 24 tanpa rating latih).
- **Film di luar 5 uji yang sudah dirating pengguna:** tidak masuk kandidat dan tidak dihitung tidak relevan (aturan Kandidat evaluasi).
- **Pengguna punya rating tapi tidak mengisi kuis:** model berjalan tanpa fitur kepribadian; hasil dilaporkan terpisah.
- **Kuis setengah diisi:** sifat yang tidak terisi diberi tingkat tengah; aturannya dicatat.
- **Film tanpa pemetaan ke 32M (2.294 movieId):** tetap item, tanpa embedding konten (D14).
- **Film tanpa genre atau tag sebelum T:** tanpa embedding; keluar dari kandidat konten, tetap bisa lewat CF.
- **Baris duplikat di file kepribadian:** disimpan baris pertama per userid (Q4). Ada 14 baris berlebih, dengan 13 identik penuh dan satu userid berisi dua baris berbeda.
- **Rating kembar (diputuskan 19 Des 2026):** `ratings.csv` memuat 8.322 baris rating identik penuh, dari 7 pengguna dan 5.221 pasangan pengguna-film. Tidak ada kembaran dengan rating atau waktu berbeda. Untuk pelatihan dan evaluasi, rating dideduplikasi menjadi satu baris per (userid, movieId); split v6 dan T tetap dari rating mentah. Setelah deduplikasi, tidak ada film ganda di jendela uji, dan tidak ada film uji yang juga dirating di luar uji (D18).

## Open decisions

| ID | Keputusan | Status |
| --- | --- | --- |
| D1 | Personality 2018 untuk fase pertama; MovieLens 32M dipakai untuk metadata film (D13, D14). Tidak ada rating 32M dalam pelatihan | Diputuskan (Q1, diubah 18 Des 2026: 32M untuk metadata). Perubahan dicatat sebagai keputusan eksplisit, bukan penambahan data setelah melihat hasil |
| D2 | Replikasi Lu dan Kan 2023; Quispe Palomino opsional | Diputuskan (Q2) |
| D3 | Pengayaan sinopsis dengan LLM | Pasca-MVP |
| D4 | Profil teks kuis dan embedding | Pasca-MVP |
| D5 | LLM sebagai reranker | Tahap LLM (pasca-MVP). 21 Des 2026: Qwen3.5-2B rev 15852e8, skor satu forward pass (pointwise ya/tidak per film sejak 21 Des 2026), seed 42–46, batch dibekukan di 4, tanpa cache; mode A tidak dipakai. Lihat Tahap LLM |
| D6 | Penjelasan per rekomendasi | Pasca-MVP |
| D7 | Two-Tower sebagai generator kandidat tambahan | Ditutup 18 Des 2026 sebagai pasca-MVP. Tidak memblokir MVP |
| D8 | Instrumen kuis: TIPI sepuluh butir | Diputuskan. Lisensi TIPI belum dicek ulang, perlu dicek sebelum demo publik |
| D9 | Hosting: demo statis | Diputuskan. Harga Spaces CPU Basic belum dicek ulang |
| D10 | Artefak turunan Personality 2018 di demo publik | Diputuskan: tidak dipublikasikan tanpa izin tertulis GroupLens (Q8) |
| D11 | Split pengguna dulu, 20% cold start, cutoff global T untuk pengguna hangat | Dibekukan di v6 (seed 42, T = 2015-10-03 16:28:17); dicatat ulang di v8 |
| D12 | Kuis dengan 3 tingkat per sifat, 243 profil, nilai representatif median pengguna latih | Diputuskan (Q10), dengan AC10 sebagai pengecekan |
| D13 | Embedding dari genre dan tag MovieLens 32M, tag hanya sebelum T; TMDB pasca-MVP | Diputuskan 18 Des 2026 |
| D14 | Kesamaan movieId Personality 2018 dan MovieLens 32M | Ditutup 18 Des 2026: 93,5% cocok; 20 film teratas cocok dengan judul. 2.294 movieId tanpa pemetaan tetap item (dugaan penyebab belum terbukti) |
| D15 | T = kuantil 80% timestamp rating pengguna hangat, dihitung sekali dari timestamp saja | Dibekukan: 2015-10-03 16:28:17 |
| D16 | Pemecah seri: urutan `(timestamp, movieId)` menaik | Diputuskan |
| D17 | Uji K = 0 dan K = 5 adalah 5 rating terakhir; K = 5 memakai 5 pertama sebagai konteks | Diputuskan |
| D18 | Kandidat tidak mencakup film yang sudah dirating di luar 5 uji | Diputuskan |
| D19 | Protokol replikasi AC4: 99 negatif per uji, seed 42, dengan batas interpretasi (Krichene dan Rendle 2020) | Diputuskan 18 Des 2026 |

**Tindakan di luar dokumen:** permintaan izin tertulis ke GroupLens (grouplens-info@umn.edu, sesuai README) perlu dikirim oleh Faisa. Tindakan ini belum dilakukan. Cek ketentuan TIPI dan harga Spaces CPU Basic juga masih terbuka.

## Fakta vs asumsi

**Terverifikasi dari sumber**

- Personality 2018: README menyebut file kepribadian berisi 1.834 pengguna. Dari perhitungan terhadap file, 1.820 pengguna unik, 1.028.751 rating, dan 35.196 film unik.
- Rentang timestamp rating Personality 2018: 1997-09-17 16:40:20 sampai 2019-01-25 01:31:17. Kolom timestamp berupa teks dan harus diparse sebelum dihitung.
- README MovieLens 32M: 87.585 film, rentang 1995-01-09 sampai 2023-10-12. Lisensi riset, distribusi ulang dengan syarat sama, larangan komersial, dan sitasi Harper dan Konstan 2015 dicocokkan dengan README.
- 32.902 dari 35.196 movieId Personality 2018 ada di `movies.csv` 32M (93,5%). 20 film paling sering dirating di Personality 2018 (misalnya The Matrix, Forrest Gump, The Shawshank Redemption) memiliki judul yang sama di 32M.
- Ketentuan riset, larangan distribusi ulang, sitasi, dan larangan klaim dukungan Personality 2018 dicocokkan dengan README.
- Personality 2018 memuat skor Big Five dan kuis TIPI sepuluh butir (deskripsi dataset). Pemeriksaan ke paper Nguyen dkk. 2018 belum dilakukan.
- Karumur dkk. 2018 menganalisis 1.840 pengguna MovieLens (abstrak).
- Lu dan Kan 2023 memakai subset Personality 2018 dengan 678 pengguna (filter tidak dijelaskan). Jumlah rating di paper belum diverifikasi.
- Krichene dan Rendle 2020 (KDD ‘20, DOI 10.1145/3394486.3403226) membahas inkonsistensi metrik dengan negatif sampel.
- Sitasi dan DOI paper Nguyen dkk. 2018, Karumur dkk. 2018, Harper dan Konstan 2015, dan Krichene dan Rendle 2020 sudah dicek.

**Belum bisa dipastikan**

- Angka dan ketentuan MovieLens genre dan tag di luar `movies.csv` dan `tags.csv` 32M.
- Lisensi TIPI untuk pemakaian di demo.
- Klaim “lebih dari 1.800 pengguna selama 6 bulan” di paper Nguyen dkk. 2018.
- Klaim per sifat dan klaim peningkatan kecil di Lu dan Kan 2023.
- Dataset dan kode Quispe Palomino dkk. 2026.
- Harga Hugging Face Spaces untuk CPU Basic, dan apakah Gradio atau Docker Spaces memerlukan paket berbayar.
- Kapasitas VRAM yang bisa dipakai CUDA di laptop ini.
- Protokol split, sampling negatif, dan hyperparameter Lu dan Kan 2023 untuk Personality 2018.
- Dugaan penyebab 2.294 movieId yang tidak cocok di 32M, belum dibuktikan dari sumber.

**Asumsi**

- Kepribadian membantu rekomendasi film untuk pengguna baru; ini yang diuji AC1.
- Embedding dari genre dan tag cukup untuk kandidat konten di MVP; ini dicatat sebagai keterbatasan karena lebih miskin dari sinopsis.
- Protokol replikasi di bagian Protokol replikasi (AC4) adalah asumsi kami, karena paper tidak menjelaskannya.
- Kode ranker dan harness evaluasi RetailRocket bisa dipakai ulang dengan sedikit perubahan.
- Subset 678 pengguna Lu dan Kan tidak direplikasi; replikasi memakai 1.819 pengguna penuh.

## Catatan review

- **Kebocoran T:** T dihitung dari timestamp rating pengguna hangat, termasuk timestamp yang nanti menjadi uji. Ini pilihan desain. Tidak ada rating dan tidak ada output model yang dibaca.
- **Data latih lebih baru dari sebagian uji cold start:** 544 baris uji sebelum T. Lihat Keterbatasan split cold start.
- **Kebocoran 32M:** rating 32M tidak dipakai. Tag 32M hanya dipakai jika timestamp-nya sebelum T.
- **Dua protokol evaluasi:** protokol replikasi untuk AC4 dan protokol PersonaRec untuk AC2, AC3, dan AC11. Angka keduanya tidak dibandingkan langsung.
- **AC1:** bias rating per pengguna dinormalisasi dulu, lalu pilihan implisit diuji terpisah dari deviasi rating. Normalisasi ini adalah pilihan desain kami; belum diverifikasi dari Karumur dkk. 2018. Tanpa normalisasi, efek bias rating dan efek kepribadian bisa tercampur.
- **Pengayaan LLM ditunda:** baru dipertimbangkan setelah baseline dan ranker berjalan dan terukur.
