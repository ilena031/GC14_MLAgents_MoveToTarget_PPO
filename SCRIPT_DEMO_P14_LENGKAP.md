# Script Demo Praktikum 14 — ML-Agents MoveToTarget (PPO)

**Durasi:** ±12 menit demo + tanya jawab\
**Pembagian peran:**

| Orang | Peran | Bagian |
|---|---|---|
| **Orang 1** | Pembuka & environment | Konsep RL, scene, Heuristic (WASD) |
| **Orang 2** | Desain agent | Observation, action, reward, episode (kode) |
| **Orang 3** | Training & hasil | PPO YAML, training live, grafik, inference ONNX, eksperimen |

> Ganti "Orang 1/2/3" dengan nama masing-masing. Teks di blok **[LAYAR]** = apa yang ditampilkan/diklik, teks biasa = yang diucapkan.

---

## Persiapan sebelum demo (wajib, ±10 menit sebelumnya)

1. Buka project `~/UnityProjects/GC14_MLAgents_MoveToTarget_PPO` di Unity, buka scene `Assets/Scenes/MLAgents_MoveToTarget.unity`.
2. Klik **Tools → P14 ML-Agents → 5. Set Behavior Type = Heuristic Only (WASD)** (untuk bagian Orang 1).
3. Buka terminal, siapkan (jangan di-enter dulu):
   ```bash
   conda activate mlagents
   cd ~/UnityProjects/GC14_MLAgents_MoveToTarget_PPO
   mlagents-learn config/MoveToTarget.yaml --run-id=Demo_Live --force
   ```

4. Terminal kedua: jalankan `tensorboard --logdir results`, lalu buka http://localhost:6006 di browser (tab siap).
5. Buka `Assets/Scripts/MoveToTargetAgent.cs` di code editor (untuk Orang 2).
6. Buka `results/reward_comparison.png` (cadangan kalau TensorBoard bermasalah).
7. Gladi sekali: pastikan WASD jalan dan Play tidak error.

---

## BAGIAN 1 — Orang 1: Pembuka & Environment (±3 menit)

**Orang 1:**
"Assalamualaikum / selamat pagi. Kami kelompok … akan mendemokan Praktikum 14, yaitu Reinforcement Learning menggunakan Unity ML-Agents.

Tujuannya: kami membuat agent berbentuk bola yang **belajar sendiri** bergerak menuju target, tanpa kami tuliskan aturan seperti 'kalau target di kanan, gerak ke kanan'. Kami hanya memberi agent **observation, action, dan reward**, lalu agent belajar lewat ribuan percobaan menggunakan algoritma **PPO**."

**[LAYAR]** Tunjukkan Hierarchy: `TrainingArea` → `Ground`, `Agent`, `Target`.

"Ini environment-nya. Ada satu `TrainingArea` sebagai parent, isinya:

- **Ground**, lantai 10×10 dengan Box Collider,
- **Agent**, bola biru dengan Rigidbody, jadi geraknya pakai physics dan punya momentum,
- **Target**, silinder kuning dengan collider *Is Trigger* dan tag `Target`.

Semua posisi pakai `localPosition` terhadap TrainingArea, jadi arena ini bisa diduplikasi untuk parallel training. Nanti teman saya tunjukkan kami pakai 8 arena sekaligus."

**[LAYAR]** Klik `Agent` → tunjukkan Inspector: `Behavior Parameters`, `Decision Requester`, `Max Step = 500`.

"Di Agent ada tiga komponen ML-Agents: script `MoveToTargetAgent`, **Behavior Parameters** dengan Behavior Name `MoveToTarget`, dan **Decision Requester** dengan Decision Period 5.

Sebelum training, kami wajib uji environment-nya dulu secara manual dengan mode **Heuristic Only**. Kalau manusia saja tidak bisa menyelesaikan, AI juga tidak akan bisa."

**[LAYAR]** Tekan **Play** → gerakkan bola dengan **WASD** ke target (1–2 kali), lalu sengaja jatuhkan dari pinggir (1 kali).

"Bisa dilihat: agent bisa bergerak, saat menyentuh target episode di-reset dan posisi target pindah acak. Saat jatuh, episode juga di-reset. Berarti environment sudah benar.

Selanjutnya, [nama Orang 2] akan menjelaskan apa yang dilihat dan dilakukan agent."

**[LAYAR]** Stop Play.

---

## BAGIAN 2 — Orang 2: Observation, Action, Reward (±3,5 menit)

**[LAYAR]** Buka `MoveToTargetAgent.cs`, scroll ke `CollectObservations`.

**Orang 2:**
"Terima kasih. Saya jelaskan desain agent-nya dalam empat bagian: observation, action, reward, dan episode.

**Pertama, observation**, yaitu informasi yang diterima agent. Ada **5 angka**:

- **1–2. Arah ke target** di sumbu X dan Z, dari `target.localPosition − transform.localPosition` yang dinormalisasi,
- **3. Jarak ke target**, dinormalisasi ke 0–1,
- **4–5. Velocity agent** di X dan Z.

Kami pakai posisi **relatif**, bukan koordinat dunia, supaya agent belajar 'target ada di arah mana dari saya', bukan menghafal koordinat. Velocity dimasukkan karena agent digerakkan pakai gaya, jadi dia perlu tahu sedang meluncur secepat apa supaya bisa mengerem. Jumlahnya 5, harus sama dengan Space Size di Behavior Parameters."

**[LAYAR]** Scroll ke `OnActionReceived`.

"**Kedua, action.** Agent punya **2 continuous action**, nilainya −1 sampai 1: `moveX` dan `moveZ`. Nilai itu dikalikan `moveForce` lalu diberikan lewat `rb.AddForce`. Kecepatan dibatasi maksimal 5.

**Ketiga, reward:**

- **+1** kalau menyentuh target, di `OnTriggerEnter`,
- **−1** kalau jatuh dari arena,
- **−0.001** setiap step, supaya agent terdorong menyelesaikan tugas secepat mungkin.

Reward-nya sengaja sederhana. Kalau kami kasih reward setiap kali mendekat, agent bisa melakukan *reward hacking*: mondar-mandir mendekat-menjauh untuk mengumpulkan reward tanpa pernah sampai ke target."

**[LAYAR]** Scroll ke `OnEpisodeBegin`.

"**Keempat, episode.** Episode selesai kalau target tercapai, agent jatuh, atau sudah 500 step. Setiap episode baru, velocity di-reset ke nol, lalu posisi agent dan target **diacak**. Kami tambahkan jarak minimum 1,5 supaya agent tidak spawn menumpuk dengan target, karena itu bisa memberi reward +1 gratis.

Untuk proses training-nya, saya serahkan ke [nama Orang 3]."

---

## BAGIAN 3 — Orang 3: Training, Hasil, Inference (±5 menit)

**[LAYAR]** Buka `config/MoveToTarget.yaml`.

**Orang 3:**
"Terima kasih. Training-nya pakai **PPO, Proximal Policy Optimization**. Konfigurasinya ada di file YAML ini: `trainer_type: ppo`, network 2 layer × 128 neuron, learning rate 3e-4, gamma 0.99, dan maksimal 500 ribu step. Nama behavior di YAML harus sama persis dengan di Unity, yaitu `MoveToTarget`.

Saya tunjukkan training-nya secara live."

**[LAYAR]** Di Unity: **Tools → P14 ML-Agents → 4. Set Behavior Type = Default**. Di terminal: tekan Enter pada perintah `mlagents-learn`. Tunggu muncul tulisan *"Start training by pressing the Play button"* → tekan **Play** di Unity.

"Sekarang Unity terhubung ke Python trainer. Bisa dilihat di awal, gerakan agent masih **acak**: sering jatuh dan menjauh dari target. Itu normal, karena dia belum tahu hubungan antara observation, action, dan reward."

**[LAYAR]** Biarkan ±40–60 detik, tunjukkan log terminal (`Mean Reward` mulai naik), lalu **Ctrl+C sekali** di terminal.

"Karena training penuh butuh sekitar 12 menit, kami hentikan dulu. Kami sudah menjalankan training lengkap sebelumnya pakai **8 arena paralel**. Hasilnya ini."

**[LAYAR]** Buka TensorBoard (atau `reward_comparison.png`) → grafik **Cumulative Reward** dan **Episode Length**.

"Grafik kiri cumulative reward. Di awal sekitar **−0,84**, artinya agent lebih sering jatuh. Di sekitar 70 ribu step sudah di atas 0,8, dan di akhir stabil di **0,945**. Grafik kanan panjang episode, turun dari sekitar 72 ke **10** decision. Artinya agent bukan cuma berhasil, tapi juga makin cepat.

Kami juga melakukan eksperimen pembanding, **Training B tanpa step penalty**. Reward akhirnya 1,0. Tapi angka itu **tidak bisa langsung dibilang lebih baik**, karena reward maksimalnya memang 1 tanpa potongan. Yang kami bandingkan perilakunya: dua-duanya 100% berhasil, panjang episodenya hampir sama (10,3 vs 10,8). Ternyata gamma 0,99 saja sudah mendorong agent cepat, dan step penalty hanya membuatnya sedikit lebih cepat."

**[LAYAR]** Di Unity: **Tools → P14 ML-Agents → 3. Assign Model + Inference Only**. Tunjukkan field **Model** = `MoveToTarget.onnx` dan Behavior Type = **Inference Only**. Tekan **Play**.

"Hasil training disimpan sebagai file **ONNX**. Model itu kami pasang di Behavior Parameters dengan mode **Inference Only**. Sekarang **Python sudah tidak dipakai sama sekali**: agent hanya menjalankan neural network hasil training. Bisa dilihat agent langsung meluncur ke target setiap kali target pindah.

Kami uji 600 episode di mode inference, hasilnya **600 berhasil, 0 jatuh, 0 timeout**. Ini bisa dilihat di Console, ada log `[EVAL]`."

**[LAYAR]** Tunjukkan Console → baris `[EVAL]` (muncul tiap 100 episode; di scene 1 arena butuh ±1–2 menit, jadi boleh cukup sebut angkanya).

---

## PENUTUP — Orang 1 (±30 detik)

**Orang 1:**
"Kesimpulannya: di ML-Agents kami tidak menulis aturan gerak. Kami mendesain **observation, action, reward, dan episode**, lalu PPO yang mencari policy-nya. Kualitas perilaku agent sangat bergantung pada desain itu. Contohnya, kalau reward salah desain, agent bisa belajar perilaku yang berbeda dari yang kita mau.

Sekian demo dari kami. Terima kasih, silakan kalau ada pertanyaan."

---

## Cadangan Tanya Jawab (siapa yang menjawab)

| Pertanyaan kemungkinan | Penjawab | Jawaban singkat |
|---|---|---|
| Kenapa pakai continuous, bukan discrete? | Orang 2 | Gerak di bidang XZ bebas ke segala arah dengan besar gaya bervariasi; discrete cuma 4–8 arah tetap. |
| Kenapa velocity perlu di-observe? | Orang 2 | Agent digerakkan pakai gaya dan punya momentum; tanpa velocity dia tidak bisa mengerem dan sering kebablasan. |
| Kenapa target diacak? | Orang 2 | Supaya agent tidak menghafal satu posisi; policy jadi general. |
| Apa beda Default, Heuristic Only, Inference Only? | Orang 1 | Default: training kalau trainer terhubung, inference kalau ada model. Heuristic: keyboard. Inference: selalu pakai ONNX. |
| Fungsi Decision Requester? | Orang 1 | Minta keputusan baru tiap 5 step; di antara itu action terakhir tetap dijalankan, jadi gerak halus dan hemat komputasi. |
| PPO itu apa? | Orang 3 | Algoritma yang memperbarui neural network supaya action yang menghasilkan reward lebih besar makin sering dipilih; perubahannya dibatasi (epsilon 0,2) supaya stabil. |
| Training vs inference? | Orang 3 | Training: Python aktif, bobot berubah, reward dipakai belajar. Inference: ONNX dipakai di Unity, bobot tetap, tanpa Python. |
| Reward tinggi = pasti bagus? | Orang 3 | Tidak. Harus dilihat perilakunya, bisa ada reward hacking. Makanya kami cek panjang episode dan success rate, bukan cuma reward. |
| Kenapa pakai 8 arena? | Orang 3 | Pengalaman terkumpul 8× lebih cepat ke policy yang sama karena Behavior Name-nya sama; ini berkat `localPosition`. |
| Kalau step penalty terlalu besar? | Orang 3 | Agent bisa belajar sengaja jatuh, karena −1 sekali lebih kecil dari penalty ratusan step (−0,05 × 500 = −25). |

---

## Rencana B kalau ada yang error saat demo

| Masalah | Solusi cepat |
|---|---|
| Terminal tidak tersambung ke Unity | Pastikan Behavior Type = **Default** (menu 4), jalankan `mlagents-learn` dulu, baru tekan Play. |
| `mlagents-learn` tidak dikenali | Lupa `conda activate mlagents`. |
| Error "run-id already exists" | Pastikan ada `--force`, atau ganti run-id. |
| WASD tidak jalan | Klik dulu jendela Game view supaya fokus; cek menu 5 (Heuristic Only). |
| Training live terlalu lama/lag | Lewati, langsung tunjukkan grafik + inference (hasil sudah ada di `results/`). |
| Inference agent diam | Field Model kosong → jalankan menu 3 lagi. |
