# Embedding film D13 (19 Des 2026)

## Keputusan (Faisa, 19 Des 2026; sebelum kode ditulis)

1. **Jenis:** embedding teks neural di GPU (PRD Goal 4, AC8).
2. **Teks per film:** genre dan tag saja, tanpa judul dan tahun. Templat: `Genres: A, B. Tags: x, y.` Bagian genre dihilangkan untuk `(no genres listed)`.
3. **Tag:** semua tag `tags.csv` 32M dengan timestamp < T, dari semua pengguna 32M. Tag dipangkas dan diubah ke huruf kecil, lalu dihitung jumlah penggunanya per film. Diambil 20 tag teratas per film (seri dipecah menurut abjad).
4. **Model:** `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensi, revisi dipatok. Tanpa fine-tuning.
5. **Normalisasi:** L2 (kemiripan = cosine), tanpa reduksi dimensi.
6. **Dependensi:** `torch` dan `transformers`, tanpa `sentence-transformers`; mean pooling ditulis sendiri. Versinya mengikuti `~/venvs/ai`, yang sudah terbukti jalan di RTX 5060. Install menunggu konfirmasi.
7. **FAISS:** ditunda. Tetangga terdekat dicari eksak dengan numpy (hasilnya sama dengan `IndexFlatIP`).
8. **Seri kemiripan:** movieId menaik.
9. **AC8:** ukur VRAM tersedia dan puncak pemakaian; ambang ≤ 80%.
10. **Cakupan langkah ini:** hanya membuat embedding, mengukur AC8, dan cek kewajaran. Evaluasi kandidat konten dikerjakan di langkah berikutnya.

## Cakupan data (dihitung 19 Des 2026)

- Film yang bisa diberi embedding: 31.713 dari 35.196.
  - 15.678 punya tag sebelum T, termasuk 62 film yang hanya punya tag.
  - 16.035 hanya punya genre.
- Tanpa embedding: 3.483 film.
  - 2.294 tidak ada di 32M (D14).
  - 1.189 tanpa genre maupun tag sebelum T.

## Cek lingkungan (19 Des 2026)

`~/venvs/ai` (Python 3.12.3, sama dengan `~/venvs/personarec`):

- `torch 2.14.1+cu132` (CUDA 13.2). `torch.cuda.is_available()` = True.
- GPU: NVIDIA GeForce RTX 5060 Laptop, compute capability (12, 0); `sm_120` ada di daftar arsitektur build.
- VRAM bebas 7.032 MiB dari 8.124 MiB. Matmul 4096 × 4096 di GPU berhasil, dengan puncak 160 MiB.
- `transformers 5.23.0`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `huggingface_hub 2.4.0`.
- Ukuran di disk: `torch` 1,2 GB dan paket `nvidia-*` 3,1 GB (15 paket). Ruang disk bebas 922 GB.

## Cek lisensi (19 Des 2026, dari halaman Hugging Face)

- `sentence-transformers/all-MiniLM-L6-v2`: lisensi **apache-2.0**, tidak di-gate. Revisi terbaru `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (lastModified 2026-06-01).
- Model dasar `nreimers/MiniLM-L6-H384-uncased`: lisensi **mit**. Model ini versi 6 lapis dari `microsoft/MiniLM-L12-H384-uncased`, yang juga berlisensi **mit**.
- **Data latih:** lebih dari 1 miliar pasangan kalimat dari sekitar 25 sumber, antara lain Reddit 2015–2018, S2ORC, MS MARCO, Stack Exchange, Yahoo Answers, COCO, Flickr30k, SNLI/MultiNLI, Natural Questions, dan Quora. **Model card tidak menyebut lisensi atau batasan pemakaian dataset-dataset itu.** Beberapa dataset (misalnya MS MARCO) dikenal punya ketentuan non-komersial, tetapi itu tidak tercantum di model card dan belum saya verifikasi per dataset.
- **Implikasi untuk PersonaRec:** pemakaian riset non-komersial sejalan dengan Aturan data PRD. Status lisensi data latih model dicatat sebagai hal yang belum diverifikasi, terutama sebelum demo publik (AC9). **Pembaruan 20 Des 2026:** Faisa menganggap bagian MiniLM dari AC9 selesai, karena bobot model dan dataset latih tidak didistribusikan dan pemakaiannya non-komersial. Rincian di `docs/demo.md`.
- **Pooling menurut model card:** mean pooling dengan attention mask, lalu normalisasi L2. Teks lebih dari 256 word piece dipotong.

## Install (19 Des 2026, disetujui Faisa)

- Ke `~/venvs/personarec`: `torch 2.14.1+cu132`, `transformers 5.23.0`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `huggingface_hub 2.4.0`, beserta dependensi wajibnya. Totalnya 54 paket.
- **Semua versi dipatok sama dengan `~/venvs/ai`** lewat `requirements/constraints-embed.txt`. Tanpa constraints, pip akan memasang 17 dependensi turunan dengan versi lebih baru, termasuk `cuda-bindings`, `nvidia-nvjitlink`, dan `cuda-pathfinder`.
- numpy 2.5.5, pandas 3.1.2, dan pytest tidak berubah. `pip check` bersih.
- `pyproject.toml` mendapat extra `embed`.

## Hasil (19 Des 2026)

Dijalankan dengan `scripts/make_embeddings_d13.py`, 32 detik. Keluaran ada di `data/processed/movie_emb_d13*.npy` dan `movie_emb_d13_meta.json` (tidak masuk git).

- **Cakupan** sama dengan perhitungan awal: 31.713 film diberi embedding.
  - 15.678 film punya tag sebelum T, 16.035 hanya genre, 62 hanya tag.
  - 3.483 film tanpa embedding: 2.294 karena D14, dan 1.189 tanpa genre maupun tag.
- **Teks unik:** hanya 15.404. Kalimat awal di sini menyebut film dengan teks sama mendapat vektor identik; itu ternyata tidak benar untuk run pertama (lihat bagian perubahan di bawah).
- **AC8: lulus.** Puncak 3.862 MiB dari 7.032 MiB VRAM tersedia, yaitu 54,9% (batas 80%).
  - Puncak diambil dari nilai terbesar antara `max_memory_reserved` torch dan pemakaian tingkat perangkat. Pemakaian tingkat perangkat dihitung dari selisih VRAM bebas sebelum dan sesudah tahap, sehingga konteks CUDA ikut terhitung.
  - Tensor yang benar-benar dialokasikan torch hanya 1.230 MiB.
  - Parameter: batch 256, fp32, 256 token.
- **Cek:**
  - Semua vektor bernorma 1.
  - Embedding CPU dan GPU untuk 64 film identik (cosine minimum 1,000000).
  - 2 teks melebihi 256 token dan dipotong.
- **Kewajaran tetangga terdekat** (5 teratas):
  - Toy Story → Toy Story 2, A Bug's Life, Toy Story 3, Ratatouille, Finding Nemo.
  - Matrix → Matrix Reloaded, Matrix Revolutions, Gamer, Equilibrium, Dark City.
  - Star Wars IV → Empire Strikes Back, Clone Wars, Return of the Jedi, Stargate, Attack of the Clones.
  - LOTR Fellowship → Two Towers, Return of the King, LOTR 1978, dua film Hobbit.
  - Pulp Fiction → Sin City, Jackie Brown, Grindhouse, Reservoir Dogs, A Clockwork Orange.
  - **Shawshank → Hard Rain, Along Came a Spider, High Crimes, Kiss the Girls, Thick as Thieves.** Kelimanya film Morgan Freeman bergenre Crime/Drama. Tag aktor seperti "morgan freeman" mendominasi kemiripan, sementara tema film (penjara, harapan) kalah. Ini keterbatasan representasi genre+tag (D13), dicatat untuk evaluasi kandidat konten.

## Perubahan: satu vektor per teks unik (Faisa, 19 Des 2026)

**Temuan.** Saat menyiapkan kandidat konten, pemeriksa seri di `scripts/run_content.py` menghentikan run sebelum validasi dimulai. Embedding run pertama memberi 15.753 vektor berbeda untuk 15.404 teks unik.
- 349 kelompok teks identik, yang mencakup 15.388 film (kebanyakan film yang hanya punya genre), mendapat vektor yang berbeda sampai 4,5e-8 (cosine ≥ 0,99999984).
- Penyebabnya: teks yang sama diproses di batch GPU yang berbeda, dengan panjang padding yang berbeda, sehingga pembulatan floating point-nya berbeda.
- Akibatnya, urutan film yang seharusnya seri (butir 8: seri dipecah movieId menaik) ditentukan oleh noise numerik.
- Pada 613 pengguna validasi kandidat konten (data latih saja), isi top-10 berubah untuk 0 sampai 3 pengguna, tergantung N.

**Keputusan (pilihan A).** Setiap teks unik di-embed sekali, dan vektornya dipakai untuk semua film dengan teks itu (`content.embed_unique`). Alternatif lain yang tidak dipilih: membiarkannya sebagai keterbatasan, atau membulatkan skor (ambang baru).

**Run ulang (19 Des 2026, 51 detik):**
- 15.404 teks di-embed, menghasilkan 15.404 vektor berbeda. Skrip berhenti kalau dua angka ini tidak sama.
- Cakupan tidak berubah (31.713 film).
- **AC8 tetap lulus:** puncak 3.862 MiB dari 7.032 MiB (54,9%). Torch mengalokasikan 1.235 MiB.
- Norma semua vektor 1. CPU vs GPU: cosine minimum 1,000000. 2 teks dipotong.
- Tetangga kewajaran sama persis dengan run pertama.
- Selisih terhadap run pertama paling besar 4,5e-8 per komponen (cosine minimum 0,9999998).
- Tes baru: `tests/test_content.py::test_identical_texts_get_identical_vectors`.
