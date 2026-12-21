# Kelayakan Qwen3.5-2B sebagai reranker top-20 (21 Des 2026)

Tahap LLM + recsys, langkah pertama. Hanya pengecekan dan pengukuran, belum kode fitur. Semua di Linux (WSL2), venv `~/venvs/personarec`. Tidak ada paket yang dipasang atau di-upgrade.

## Pengecekan awal (tanpa unduhan)

- **transformers 5.23.0 mendukung** arsitektur `qwen3_5` (`Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM`). Config resmi ditulis dengan 4.57.0.dev0.
- Jalur cepat Gated DeltaNet (`fla`, `causal_conv1d`, `kernels`) tidak terpasang, jadi dipakai fallback torch murni. `accelerate` juga tidak ada, jadi model dimuat dengan `.to("cuda")`. Keduanya sengaja dibiarkan sampai ada hasil ukur.
- GPU: RTX 5060 Laptop (sm_120), bf16 didukung. `torch.cuda.mem_get_info` melaporkan 6,87 dari 7,93 GiB kosong.
- Model card (rev `15852e8c16360a2fea060d615a32b45270f8a8fc`, Apache-2.0): 2,27 miliar parameter (termasuk encoder visi), bobot bf16 4,55 GB, mode bawaan non-thinking. Perkiraan VRAM: bobot sekitar 4,24 GiB, KV cache sekitar 12 KiB per token (hanya 6 dari 24 lapisan full attention), dan state DeltaNet sekitar 19 MB per sekuens.

## Unduhan (disetujui Faisa)

- `hf download Qwen/Qwen3.5-2B --revision 15852e8…` ke `HF_HOME=~/AI-ENGINEERING/models/huggingface`. Ukurannya sekitar 4,3 GiB di disk; huggingface_hub 2.4 menyimpannya sebagai symlink ke blob store bersama di `hub/blobs/`.
- SHA-256 berkas safetensors cocok dengan API HF: `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1`.

## Pengukuran kecepatan: TERHAMBAT

Skrip ada di scratchpad (`bench_qwen35.py`), belum di repo. Isinya:
- 30 pengguna cold start (seed 42), hanya skor kepribadian, tanpa rating.
- 20 film kandidat acak dari `movies.csv` (judul + genre). Kandidat sengaja tidak diambil dari ranker supaya data uji tidak tersentuh; untuk kecepatan, yang penting hanya panjang prompt.
- Mode A: generate listwise. Mode B: satu forward pass, logit label A–T.
- Batch 1, 2, 4, dan 8.

**Hasil:** pemuatan model gagal dengan `torch.OutOfMemoryError` ketika baru 1,17 GiB teralokasi, padahal driver melaporkan sekitar 5,7 GiB kosong. Jadi belum ada angka kecepatan.

Tes alokasi torch murni, tanpa model:

| Tes | Hasil |
| --- | --- |
| Satu tensor 1,0 GiB | berhasil |
| Satu tensor 1,5 / 2 / 3 / 5 GiB | gagal |
| Potongan 24 MiB, akumulasi | gagal di sekitar 1,9 GiB |
| Potongan 256 MiB, akumulasi | gagal di 1,5 GiB |
| Venv `~/venvs/ai` (torch yang sama), potongan 256 MiB | gagal di 512 MiB |

`nvidia-smi` dari WSL maupun dari Windows menunjukkan 0 MiB terpakai dan tidak ada proses yang memakai GPU. Di dalam WSL, RAM tercatat 7,8 GiB, terpakai 3,6 GiB, dan tersedia 4,2 GiB.

**Interpretasi (dugaan, belum terbukti):** batas ini bersifat sistem, bukan dari model atau venv, dan besarnya berubah-ubah. Itu konsisten dengan tekanan memori di sisi host Windows (WDDM) atau batas di WSL. Perbaikannya ada di sisi Windows dan menjadi keputusan Faisa. Tidak ada konfigurasi yang diubah.

**Penyebab (dicek Faisa di Windows):** RAM Windows penuh. Available 731 MB, Committed 26,3 dari 28,2 GB. Di WSL2, alokasi GPU lewat WDDM ikut dibatasi oleh memori host. Setelah Docker Desktop dan aplikasi berat ditutup, Available naik ke 3,3 GB dan alokasi di WSL tembus 6,0 GiB (12 × 0,5 GiB). Tidak ada konfigurasi yang diubah.

**Syarat sebelum run GPU berikutnya:** tutup Docker Desktop dan aplikasi berat, lalu pastikan Available RAM Windows ≥ 3 GB.

## Hasil pengukuran (21 Des 2026, run tunggal)

- WSL di-restart dan scratchpad ikut terhapus. Skrip ditulis ulang dengan isi yang sama persis, lalu dijalankan sekali dengan `HF_HUB_OFFLINE=1`.
- `AutoModelForCausalLM` memuat hanya bagian bahasa (`Qwen3_5ForCausalLM`, 1,88 miliar parameter, tanpa encoder visi).
  - Waktu muat: 7,5 detik.
  - VRAM setelah muat: 3,51 GiB.
- Panjang prompt: A median 526 token (505–564), B median 470 token (449–508).
- Kernel cepat tidak terpasang, jadi semua lapisan DeltaNet memakai fallback PyTorch. transformers memperingatkan "much slower".
- Warmup memakai 3 prompt pertama. Setelah itu ke-30 prompt diukur.

| Mode | Batch | Prompt/detik | Median detik/prompt | Prefill tok/detik | Decode tok/detik | VRAM puncak (GiB) | Tidak valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B, satu forward | 1 | 8,8 | 0,107 | 4.270 | – | 3,62 | 0% |
| B | 2 | 12,1 | 0,081 | 5.830 | – | 3,71 | 0% |
| B | 4 | **12,4** | 0,079 | 5.940 | – | 3,88 | 0% |
| B | 8 | 11,8 | 0,083 | 5.650 | – | 4,22 | 0% |
| A, generate | 1 | 0,27 | 3,51 | 4.460 | 27 | 3,63 | 13,3% |
| A | 2 | 0,50 | 1,86 | 5.760 | 50 | 3,73 | 16,7% |
| A | 4 | 0,85 | 1,07 | 5.920 | 88 | 3,91 | 13,3% |
| A | 8 | **1,30** | 0,76 | 5.380 | 142 | 4,28 | 13,3% |

- Mode A menghasilkan rata-rata 95 token per prompt. Waktunya hampir seluruhnya habis di decode.
- Untuk mode B, "tidak valid" berarti argmax tidak jatuh pada label A–T, dan itu 0%. Top-1 pada batch 2/4/8 hanya cocok 93–97% dengan batch 1, kemungkinan karena padding kiri dan bf16. Artinya hasil bergantung pada ukuran batch, sehingga ukuran batch harus dibekukan.
- **Catatan kualitas, bukan bagian pengukuran:** kedua sampel keluaran mode A yang disimpan per batch semuanya berupa urutan identitas `[1] > [2] > … > [20]`, yaitu model menyalin urutan masukan. Skrip hanya menyimpan 2 sampel, jadi porsinya di 30 prompt belum diketahui. Kalau pola ini umum, mode A dengan prompt ini tidak me-rerank apa pun. Kandidat di sini acak, bukan keluaran ranker.

## Perkiraan waktu per jumlah seed

Asumsinya: 364 pengguna cold start × 3 konfigurasi (misalnya K = 0, K = 5, placebo), atau 1.092 prompt per seed. Throughput terbaik yang dipakai: A batch 8 dan B batch 4. Waktu muat model (7,5 detik) diabaikan. Kalau konfigurasinya 6, kalikan dua.

| Seed | Prompt | Mode A (1,30/detik) | Mode B (12,4/detik) |
| --- | --- | --- | --- |
| 1 | 1.092 | ~14 menit | ~1,5 menit |
| 3 | 3.276 | ~42 menit | ~4,4 menit |
| 5 | 5.460 | ~70 menit | ~7,4 menit |

**Greedy dan cache:** dengan greedy, prompt yang sama selalu memberi keluaran yang sama, jadi LLM tidak punya varians antar seed. Seed hanya bekerja lewat ranker hulu (top-20) dan permutasi placebo. Kalau keluaran di-cache per hash prompt, biayanya mengikuti jumlah prompt unik, bukan jumlah seed. Di demo, ranker K = 0 menghasilkan daftar yang hampir sama antarprofil (`docs/demo.md`), jadi jumlah prompt unik bisa jauh lebih kecil.

## Keputusan (Faisa, 21 Des 2026)

"Mode B, 5 seed":
- Reranker LLM memakai mode B (skor satu forward pass), seed 42–46.
- Ukuran batch dibekukan di 4.
- Tanpa cache untuk saat ini.
- Mode A tidak dipakai. Temuan salin urutan dicatat sebagai keterbatasan.

Angka ringkas pengukuran disimpan di `docs/bench_qwen35_2b.json`: tanpa userid, tanpa judul film, dan tanpa sampel keluaran. Skrip bench hanya ada di scratchpad; hash-nya ada di JSON tersebut.

## Usulan desain implementasi (belum diputuskan, belum dijalankan)

Rekomendasi diberi tanda **(R)**.

1. **Template prompt.** Bahasa Inggris, label A–T (sudah diverifikasi masing-masing satu token). Isinya:
   - lima skor Big Five dengan satu desimal;
   - 5 film konteks K = 5 beserta rating-nya;
   - 20 kandidat berupa judul (tahun) dan genre;
   - instruksi "Answer with a single letter only".
   Pilihan urutan kandidat:
   - (a) urutan hybrid **(R)**: deterministik dan tanpa penyetelan;
   - (b) urutan acak dengan seed: menetralkan bias posisi, tetapi menambah satu sumber variasi.
   Template disimpan sebagai konstanta, dan SHA-256-nya dibekukan.
2. **Cara membaca skor.** Ambil logit 20 token label di posisi terakhir (`logits_to_keep=1`), lalu log-softmax atas 20 label saja. Urutkan menurun; seri dipecah dengan peringkat hybrid. Ambil top-10.
   - (a) Skor LLM murni **(R)**: tanpa bobot yang perlu dituning.
   - (b) Fusi dengan peringkat hybrid, misalnya RRF atau bobot linear yang dipilih di validasi: menambah derajat kebebasan.
3. **Placebo LLM** **(R)**: prompt yang sama dengan skor kepribadian yang dipermutasi per seed, memakai permutasi placebo yang sudah ada. Ini analog AC11 untuk klaim "LLM memakai kepribadian". Biayanya dua kali lipat, sekitar 3 menit per seed.
4. **Manifest beku `configs/llm_rerank_frozen.json`**, berisi:
   - model dan revisi, SHA-256 safetensors, hash berkas tokenizer dan chat template;
   - hash template prompt, label, batch 4, bf16, padding kiri, `enable_thinking=False`;
   - versi torch dan transformers;
   - SHA-256 `configs/hybrid_frozen.json`, seed 42–46, k_in = 20, k_out = 10.
   Pengecekannya meniru `hybrid.verify_frozen`: file ter-commit, working tree bersih, semua hash cocok.
5. **Guard.**
   - Run uji hanya boleh sekali, dengan penanda `data/processed/llm_rerank_test_v6.started`.
   - `HF_HUB_OFFLINE=1`.
   - Preflight alokasi CUDA ≥ 5 GiB: kalau gagal, berhenti dengan pesan soal RAM Windows.
   - Reproduksi hybrid wajib persis: NDCG@10 hybrid K = 5 harus sama dengan angka beku (validasi 0,0519, uji 0,0346), toleransi 1e-12.
   - Setiap daftar berisi 10 film unik dari top-20.
   - Prompt tidak boleh memuat film target atau rating di luar konteks K = 5.
   - VRAM puncak dicatat untuk AC8.
6. **File.**
   - `src/personarec/llm_rerank.py`: fungsi murni prompt, label, dan skor, plus muat model.
   - `scripts/run_llm_rerank_validation.py`
   - `scripts/run_llm_rerank_test.py`
   - `scripts/bench_llm_rerank.py`: skrip bench dipindah dari scratchpad.
   - `tests/test_llm_rerank.py`: tes CPU dengan logit palsu dan tokenizer lokal (skip jika tidak ada di cache). Isinya:
     - hash template;
     - label satu token;
     - urutan skor dan pemecah seri;
     - tidak ada target di prompt;
     - guard penanda;
     - batch 4 terkunci.
7. **Urutan validasi sebelum uji.**
   1. Tes unit.
   2. Smoke 30 pengguna V: kecepatan, VRAM, dan bias posisi (sebaran label argmax per posisi).
   3. Validasi penuh V (241 pengguna eligible K = 5), seed 42–46: LLM-rerank − hybrid dan LLM-rerank − LLM-placebo, NDCG@10, bootstrap berpasangan. Recall@20 kandidat dilaporkan sebagai batas atas manfaat rerank.
   4. Pembekuan manifest dan commit (oleh Faisa).
   5. Uji sekali di cold start K = 5 (n = 324). Uji utama tahap LLM: LLM-rerank − hybrid, semua item, NDCG@10, rata-rata per pengguna atas 5 seed, bootstrap berpasangan 10.000 kali (seed 42), interval 95%. Lulus jika batas bawah > 0. Pembanding lain (LLM-placebo, K = 0) eksploratif dengan Holm.
   **(R)** Uji tetap dijalankan apa pun hasil validasi, dan hasilnya dilaporkan apa adanya. Validasi tidak dipakai untuk menyetel opsi 1–3 setelah melihat angka; opsinya diputuskan sekarang.

## Keputusan desain (Faisa, 21 Des 2026)

"Setuju semua" untuk butir 1–7 beserta rekomendasinya: kandidat diurutkan menurut peringkat hybrid, skor LLM murni dengan seri dipecah hybrid, placebo LLM per seed, manifest beku, guard, file, dan urutan kerja. Uji tetap dijalankan apa pun hasil validasi. Dicatat juga di PRD (Tahap LLM).

## Implementasi dan smoke test (21 Des 2026)

**Kode baru** (file yang di-hash di `hybrid_frozen.json` tidak diubah; 62 hash masih cocok):
- `src/personarec/llm_rerank.py`:
  - template prompt dengan hash yang dikunci (`9e882285…`);
  - `build_prompt` dan `make_prompt`; film tanpa metadata ditulis "Unknown title";
  - `check_prompt_inputs`, `label_scores`, `rerank`;
  - `batches` (batch dikunci di 4), `check_not_started`, `cuda_preflight` (≥ 5 GiB);
  - `verify_model` (SHA-256 bobot) dan `LLMScorer`.
- `scripts/run_llm_rerank_validation.py`:
  - Top-20 hybrid untuk V direproduksi lewat jalur validasi hybrid: ranker R dengan early stopping di V. Round dan NDCG@10 per seed harus sama persis dengan file beku.
  - `--smoke`: 30 pengguna, seed 42, tanpa NDCG.
  - Tanpa flag: validasi penuh, lalu menulis `configs/llm_rerank_frozen.json`.
- `scripts/run_llm_rerank_test.py`: uji sekali. Ditulis saja, belum dijalankan.
- `tests/test_llm_rerank.py`: 10 tes. Seluruh suite lulus, 147 tes.

**Smoke test** (30 pengguna V acak dengan seed 42 dari 241, seed 42, sifat asli dan placebo; tanpa NDCG; `data/processed/llm_rerank_smoke_v6.json`):
- Preflight CUDA ≥ 5 GiB lolos. Reproduksi hybrid V seed 42 persis, dalam 112 detik termasuk fit generator.
- Model dimuat dalam 9,4 detik. VRAM setelah muat 3,51 GiB; puncak 4,01 GiB (reserved 4,31). Itu sekitar 67% dari ~6,0 GiB yang bisa dialokasikan, jadi AC8 (≤ 80%) terpenuhi.
- Kecepatan **8,3 prompt/detik** dengan batch 4 (bench sebelumnya 12,4). Penyebabnya prompt lebih panjang: rata-rata 678 token karena ada konteks K = 5, dibanding 470 di bench. Prefill 5.630 token/detik.
- Argmax di luar label 0%. Kandidat tanpa judul 0,33%.
- **Bias posisi kuat:**

  | | Urutan hybrid | Urutan dibalik (diagnostik) |
  | --- | --- | --- |
  | Label teratas = A | 53% | 57% |
  | Label teratas di A–E | 100% | 100% |
  | Histogram label teratas (A, B, C, D) | 16, 3, 10, 1 | 17, 5, 5, 3 |

  - Film teratas yang sama di kedua urutan: **0%**.
  - Rata-rata Spearman skor LLM vs peringkat hybrid: 0,67.
  - Kesimpulan: pilihan teratas model ditentukan oleh posisi label, bukan isi film. Dengan urutan hybrid, hasil rerank kemungkinan besar dekat dengan hybrid ditambah noise posisi.
- Perkiraan waktu validasi penuh sekitar 15 menit (reproduksi hybrid ~1,5–2 menit per seed, ditambah 482 prompt per seed). Uji: 6.480 prompt, sekitar 13 menit.

## Perubahan skor ke pointwise ya/tidak (Faisa, 21 Des 2026: "Pilih 3")

Perubahan ini dibuat **sebelum ada angka NDCG** (validasi belum pernah dijalankan). Alasannya bias posisi pada skor listwise A–T yang terlihat di smoke test di atas: label teratas selalu A–E, dan film teratas tidak pernah sama setelah urutan dibalik. Hasil smoke listwise disimpan di `data/processed/llm_rerank_smoke_listwise_v6.json`.

**Desain baru:**
- Satu prompt pendek per film kandidat: sifat, konteks K = 5, dan satu film, ditutup "Would this user enjoy this movie? Answer Yes or No."
- Skor = log P("Yes") yang dinormalisasi atas {Yes, No}. "Yes" dan "No" masing-masing satu token (9175, 2665).
- 20 prompt per pengguna. Hash template baru: `ed66d285…`.
- Bagian lain tetap: urutan dan pemecah seri hybrid, placebo LLM, batch 4, seed 42–46, uji yang didaftarkan, dan guard.

**Kode:** `llm_rerank.py`, kedua skrip, dan tes diperbarui. Tes LLM sekarang 11, termasuk tes bahwa prompt film tidak bergantung pada urutan kandidat. Seluruh suite lulus, 148 tes.

**Smoke pointwise** (30 pengguna V, seed 42, tanpa NDCG; `data/processed/llm_rerank_smoke_v6.json`). Container sempat restart di tengah run pertama, jadi smoke dijalankan ulang dari awal.
- Preflight CUDA ≥ 5 GiB lolos. Reproduksi hybrid V seed 42 persis (103 detik).
- Model dimuat dalam 10,3 detik. VRAM puncak 3,78 GiB (reserved 3,82), sekitar 63% dari ~6,0 GiB yang bisa dialokasikan, jadi AC8 terpenuhi.
- Kecepatan **24,3 prompt/detik** (prompt rata-rata 237 token), atau 0,82 detik per pengguna per mode.
- Argmax di luar {Yes, No} 0%. Massa P(Yes) + P(No) median 0,96 (minimum 0,91).
- **Sebaran skor:**
  - P(Yes) sempit: minimum 0,18; kuantil 10%/50%/90% = 0,32 / 0,41 / 0,50; maksimum 0,59. Hanya 12% film yang di atas 0,5.
  - Simpangan baku log P(Yes) dalam satu pengguna rata-rata 0,097.
  - **Banyak seri:** rata-rata hanya 5,8 nilai skor berbeda dari 20 film per pengguna. Dugaan penyebabnya resolusi logit bf16; belum dibuktikan. Seri dipecah peringkat hybrid sesuai keputusan, sehingga sebagian urutan akhir berasal dari hybrid.
  - Tidak ada jejak bias posisi: Spearman skor LLM vs peringkat hybrid 0,06.
  - Top-10 LLM rata-rata berbagi 5,9 film dengan top-10 hybrid.
  - LLM vs LLM-placebo: korelasi skor 0,82, dan top-10 berbagi 8,3 film. Skor kepribadian mengubah urutan, tetapi sebagian besar sinyal datang dari film dan konteks.
- **Perkiraan waktu:**
  - Validasi penuh (241 pengguna × 2 mode × 5 seed, ditambah reproduksi hybrid) sekitar 40 menit.
  - Uji (324 pengguna × 2 segmen × 2 mode × 5 seed) sekitar 1,5 jam. Prompt K = 0 lebih pendek, jadi kemungkinan lebih cepat.

## Logit Yes/No dalam fp32 (Faisa, 21 Des 2026: "Pilih 2")

Perubahan ini dibuat **sebelum ada angka NDCG**. Alasannya: dengan logit bf16, skor sering seri (rata-rata 5,8 nilai berbeda dari 20 film per pengguna), sehingga sebagian urutan akhir berasal dari pemecah seri hybrid.

**Perubahan:**
- Dua logit Yes/No sekarang = hidden state terakhir (setelah norm akhir) × baris bobot `lm_head` untuk Yes/No, keduanya dinaikkan ke float32 (`answer_logits`, `ANSWER_LOGITS_DTYPE = "float32"`). Sisa model tetap bf16.
- Logit bf16 penuh masih dihitung, tetapi hanya untuk diagnostik (argmax dan massa Yes/No).
- Skrip validasi mengecek selisih logit fp32 terhadap logit model biasa dan berhenti jika selisihnya > 0,5.
- Manifest dan skrip uji ikut mengunci `answer_logits_dtype`. Template tidak berubah (hash `ed66d285…`).
- Ada 1 tes baru: jalur bf16 menghasilkan seri, jalur fp32 tidak. Seluruh suite lulus, 149 tes.

**Smoke fp32 vs bf16** (30 pengguna V yang sama, seed 42, tanpa NDCG). Hasil bf16 disimpan di `data/processed/llm_rerank_smoke_pointwise_bf16_v6.json`, hasil fp32 di `llm_rerank_smoke_v6.json`.

| | bf16 | fp32 |
| --- | --- | --- |
| Nilai skor berbeda per pengguna (rata-rata / minimum) | 5,8 / – | **20 / 20** |
| Pengguna dengan 20 skor berbeda | – | 100% |
| Prompt/detik | 24,3 | 24,5 |
| VRAM puncak (GiB) | 3,78 | 3,79 |
| Waktu muat (detik) | 10,3 | 7,4 |
| P(Yes) min / median / maks | 0,18 / 0,41 / 0,59 | 0,20 / 0,41 / 0,58 |
| Spearman skor vs peringkat hybrid | 0,06 | 0,08 |
| Overlap top-10 LLM vs hybrid | 5,9 | 5,4 |
| Overlap top-10 LLM vs LLM-placebo | 8,3 | **9,1** |
| Korelasi skor LLM vs placebo | 0,82 | 0,85 |

- Selisih maksimum logit fp32 vs logit bf16 model biasa: 0,06, sesuai dengan resolusi bf16. Argmax di luar Yes/No tetap 0%.
- Preflight CUDA ≥ 5 GiB lolos, dan reproduksi hybrid persis.
- Biaya fp32 tidak terukur: kecepatan dan VRAM sama.
- Seri hilang sepenuhnya. Setelah seri tidak lagi dipecah hybrid, top-10 dengan sifat asli dan placebo rata-rata berbagi 9,1 dari 10 film. Artinya pengaruh skor kepribadian pada urutan LLM kecil. Ini pengamatan, bukan hasil validasi.
- Perkiraan waktu tidak berubah: validasi penuh ~40 menit, uji ~1,5 jam.

## Validasi penuh: berhenti di guard GPU (21 Des 2026, malam)

Faisa: "lanjut validas". Validasi penuh dijalankan dua kali. **Keduanya berhenti di preflight CUDA kedua**, yang dijalankan tepat sebelum model dimuat, karena alokasi hanya mencapai 3,5 GiB (< 5 GiB). Guard bekerja sesuai desain: LLM tidak jalan, tidak ada angka NDCG, tidak ada hasil validasi, dan manifest `configs/llm_rerank_frozen.json` belum ditulis.

- Kedua run: preflight pertama lolos (≥ 5 GiB), dan reproduksi hybrid V persis untuk kelima seed (round dan NDCG@10 sama dengan file beku), sekitar 7,5 menit.
- Run kedua memakai perubahan sementara, yaitu melepas memori CPU dan `malloc_trim` sebelum model dimuat. RSS proses hanya 1,33 GiB (0,89 GiB setelah dilepas), tetapi alokasi tetap gagal di 3,5 GiB. Jadi memori proses bukan penyebabnya. Perubahan itu dikembalikan, dan skrip sama lagi dengan versi yang lolos tes.
- Tes alokasi dari proses baru setelah kedua run: pertama 6,0 GiB, lalu hanya 5,0 dan 5,5 GiB. Batasnya turun dan berubah-ubah, polanya sama dengan siang tadi ketika RAM Windows penuh.
- Dugaan (belum terbukti): tekanan RAM di sisi Windows naik lagi. Perbaikannya di sisi Windows: tutup Docker Desktop dan aplikasi berat, pastikan Available ≥ 3 GB. Kebutuhan model sendiri sekitar 3,8 GiB (puncak di smoke); guard 5 GiB sengaja diberi ruang.

## Validasi penuh: hasil (21 Des 2026, run ketiga)

Faisa: "RAM sudah lega, ulang". Run ketiga memakai skrip yang sama, tanpa perubahan. Sebelum mulai, alokasi uji di proses baru mencapai 6,0 GiB. Kedua preflight lolos. Data uji tidak disentuh. Hasil agregat ada di `data/processed/results_llm_rerank_validation_v6.json`.

- Reproduksi hybrid V persis untuk kelima seed. Selisih logit Yes/No fp32 vs bf16 maksimum 0,061.
- **Kecepatan:** 48.200 prompt dengan 22,5 prompt/detik (0,89 detik per pengguna per mode). Total sekitar 44 menit, termasuk reproduksi hybrid sekitar 7 menit.
- **VRAM:** puncak 3,79 GiB (reserved 3,83). AC8 terpenuhi.
- **Diagnostik:** argmax di luar Yes/No 0%; massa Yes/No median 0,96, minimum 0,86; kandidat tanpa judul 0,44%.

NDCG@10, cold start K = 5, n = 241, rata-rata per pengguna atas seed 42–46, bootstrap berpasangan 10.000 kali (seed 42), interval 95%:

| | NDCG@10 [95%] | Per seed 42–46 |
| --- | --- | --- |
| Hybrid | 0,0519 [0,0396, 0,0651] | 0,0513 / 0,0499 / 0,0546 / 0,0533 / 0,0503 |
| LLM-rerank | 0,0466 [0,0353, 0,0588] | 0,0501 / 0,0475 / 0,0442 / 0,0468 / 0,0444 |
| LLM-placebo | 0,0462 [0,0348, 0,0585] | 0,0492 / 0,0435 / 0,0449 / 0,0478 / 0,0456 |

- **LLM − hybrid: −0,0053 [−0,0165, +0,0061].** LLM lebih rendah dari hybrid di kelima seed. Intervalnya memuat 0.
- **LLM − LLM-placebo: +0,0004 [−0,0016, +0,0023].** Kepribadian di prompt praktis tidak berpengaruh.
- Recall film relevan di top-20 hybrid per seed: 0,120 / 0,119 / 0,114 / 0,126 / 0,110. Rerank hanya bisa membantu pada sekitar 12% film relevan yang masuk top-20; itu batas atas manfaatnya.
- Hasil ini hanya informasi validasi. Sesuai keputusan, tidak ada opsi yang disetel berdasarkan angka ini, dan uji tetap dijalankan apa pun hasilnya. Uji butuh izin terpisah.

**Pembekuan:** `configs/llm_rerank_frozen.json` sudah ditulis, berisi konfigurasi, angka validasi, versi model dan pustaka, dan hash 5 file: `llm_rerank.py`, kedua skrip, tes, dan `hybrid_frozen.json`. Semua hash dicek cocok dengan file saat ini, dan manifest tidak memuat userid. Skrip uji hanya mau jalan setelah file ini di-commit dan working tree bersih.

## Uji tahap LLM (21 Des 2026, run tunggal)

Faisa commit dan push di `feadcf7` (working tree bersih), lalu memberi izin: "jalankan uji sekarang". Sebelum run, alokasi uji di proses baru mencapai 6,0 GiB, dan belum ada hasil atau penanda uji. `scripts/run_llm_rerank_test.py` dijalankan **sekali**, mulai 22.35 WIB. Durasinya 78 menit (4.692 detik), dan VRAM puncak 3,79 GiB. Tidak ada penyetelan dan tidak ada run ulang. Hasil agregat tanpa userid ada di `data/processed/results_llm_rerank_test_v6.json`; penandanya `llm_rerank_test_v6.started`.

**Pengaman yang lolos:**
- `hybrid_frozen.json` (62 hash) dan `llm_rerank_frozen.json` (5 hash): ter-commit, tree bersih.
- Hash input, template, dan bobot model; konfigurasi beku; preflight CUDA ≥ 5 GiB.
- Hybrid mereproduksi NDCG@10 uji utama per seed persis, untuk K = 5 dan K = 0.

### Uji utama: TIDAK LULUS

LLM-rerank − hybrid, cold start K = 5, semua item, NDCG@10, n = 324:

**−0,0104 [−0,0178, −0,0033]**

Batas bawah interval tidak di atas 0. Seluruh interval di bawah 0, jadi LLM-rerank secara signifikan **lebih buruk** dari hybrid. LLM lebih rendah di 5 dari 5 seed.

| K = 5, n = 324 | NDCG@10 [95%] | Per seed 42–46 |
| --- | --- | --- |
| Hybrid | 0,0346 [0,0254, 0,0445] | 0,0352 / 0,0349 / 0,0339 / 0,0363 / 0,0328 |
| LLM-rerank | 0,0243 [0,0175, 0,0317] | 0,0269 / 0,0215 / 0,0242 / 0,0234 / 0,0253 |
| LLM-placebo | 0,0251 [0,0181, 0,0329] | 0,0248 / 0,0242 / 0,0254 / 0,0250 / 0,0262 |

### Eksploratif (Holm atas 3 interval)

| Selisih NDCG@10 | Rata-rata [95%] | p_boot | p_Holm |
| --- | --- | --- | --- |
| K = 5: LLM − LLM-placebo | −0,0008 [−0,0024, +0,0006] | 0,281 | 0,281 |
| K = 0: LLM − hybrid | −0,0113 [−0,0192, −0,0038] | 0,003 | **0,010** |
| K = 0: LLM − LLM-placebo | −0,0007 [−0,0016, +0,0001] | 0,093 | 0,186 |

- K = 0, n = 324: hybrid 0,0324 [0,0238, 0,0417]; LLM 0,0211 [0,0145, 0,0286]; LLM-placebo 0,0218 [0,0151, 0,0294].
- Recall film relevan di top-20 hybrid (uji): K = 5 sekitar 0,07–0,08 per seed; K = 0 sekitar 0,07–0,08.

### Interpretasi

- Di kedua segmen, rerank Qwen3.5-2B pointwise menurunkan NDCG@10 sekitar 30% dibanding urutan ranker hybrid. Penurunan di K = 0 tetap signifikan setelah Holm.
- Skor kepribadian di prompt tidak membantu: LLM vs LLM-placebo mendekati 0 di kedua segmen, dan tidak ada yang signifikan. Ini sejalan dengan AC11 (hybrid vs placebo tidak lulus) dan dengan validasi.
- Arah hasil uji sama dengan validasi (V: −0,0053 [−0,0165, +0,0061]). Di uji efeknya lebih besar, dan intervalnya tidak lagi memuat 0.
- **Keterbatasan:**
  - Hanya satu model kecil (2B) dan satu template.
  - Mode generate tidak dipakai karena menyalin urutan masukan.
  - Skor P(Yes) sempit (median 0,41).
  - Sekitar 0,4% kandidat tanpa judul.
  - Rerank hanya bisa mengubah urutan sekitar 7–12% film relevan yang masuk top-20.
