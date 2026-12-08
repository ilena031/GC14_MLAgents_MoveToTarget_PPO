# Laporan Praktikum 14 — Reinforcement Learning dengan Unity ML-Agents

**Mata Kuliah:** Game Cerdas\
**Topik:** Training Agent MoveToTarget dengan PPO\
**Tools:** Unity 6000.6.0f1, ML-Agents (Unity package `com.unity.ml-agents` 4.2.0), Python 3.10.12 + `mlagents` 1.1.0, PyTorch 2.2.2

---

## 1. Ringkasan Implementasi

| Komponen | Isi |
|---|---|
| Scene utama | `Assets/Scenes/MLAgents_MoveToTarget.unity` (1 TrainingArea) |
| Scene parallel | `Assets/Scenes/MLAgents_MoveToTarget_Parallel.unity` (8 TrainingArea) |
| Prefab | `Assets/Prefabs/TrainingArea.prefab` (Ground, Agent, Target) |
| Script agent | `Assets/Scripts/MoveToTargetAgent.cs` |
| Script setup | `Assets/Scripts/Editor/P14SceneBuilder.cs` (menu **Tools → P14 ML-Agents**) |
| Config PPO | `config/MoveToTarget.yaml`, `config/MoveToTarget_NoStepPenalty.yaml` (salinan di `Assets/MLConfigs/`) |
| Model hasil | `Assets/Models/MoveToTarget.onnx` (Run01, terpasang, Inference Only); `Assets/Models/MoveToTarget_NoStepPenalty.onnx` (Run02) |
| Behavior Name | `MoveToTarget` |
| Observation | 5 vector (arah X, arah Z, jarak, velocity X, velocity Z) |
| Action | 2 continuous (moveX, moveZ) |
| Reward | +1 target, −1 jatuh, −0.001 per step |
| Episode | selesai saat target tercapai / jatuh / Max Step 500 |
| Decision Requester | Decision Period 5, Take Actions Between Decisions ON |

### Struktur TrainingArea

```text
TrainingArea
├── Ground  (Cube, scale 10×0.5×10, Box Collider)
├── Agent   (Sphere, Rigidbody, MoveToTargetAgent, Behavior Parameters, Decision Requester)
└── Target  (Cylinder, scale 0.8×0.25×0.8, Collider Is Trigger, Tag "Target")
```

### Perbedaan kecil dari kode modul (dan alasannya)

1. **Jarak spawn minimum (`minSpawnDistance = 1.5`)** — pada kode modul Agent dan Target bisa muncul bertumpuk, sehingga episode langsung selesai dengan reward +1 tanpa agent melakukan apa-apa. Itu memberi reward "gratis" yang mengotori data training.
2. **`toTarget.y = 0`** — arah dihitung hanya di bidang XZ. Di kode modul, selisih tinggi Agent (y=1) dan Target (y=0.75) ikut masuk ke `normalized`, sehingga arah X/Z sedikit mengecil ketika target dekat.
3. **`step_penalty` dapat diatur dari YAML** (`environment_parameters`) — agar Training B (eksperimen reward) cukup ganti file YAML tanpa build ulang. Jika tidak ada di YAML, dipakai nilai Inspector (−0.001).
4. **Statistik `[EVAL]`** — saat berjalan tanpa trainer, Console mencetak jumlah episode, sukses, jatuh, timeout tiap 100 episode (untuk menghitung success rate).
5. **Opsi `randomizeTarget`** — untuk Eksperimen 5 (fixed target) cukup uncheck di Inspector.

Catatan teknis: karena `Take Actions Between Decisions = ON`, `OnActionReceived()` dipanggil setiap Academy step (bukan hanya setiap decision), jadi step penalty dikenakan per step fisika. Dengan Max Step 500, total penalty maksimum per episode = 500 × 0.001 = 0.5.

---

## 2. Hasil Training

Training dijalankan dari standalone build (scene parallel, 8 TrainingArea, `--no-graphics`) di MacBook Air, dua run berjalan bersamaan.

| Run | Observation | Reward | Decision Period | Hasil |
|---|---|---|---:|---|
| MoveToTarget_Run01 (A) | Direction + Distance + Velocity (5) | +1 / −1 / −0.001 per step | 5 | Reward akhir **0.945**, episode ≈10 decision, 100% sukses |
| NoStepPenalty_Run02 (B) | Direction + Distance + Velocity (5) | +1 / −1 / **0** | 5 | Reward akhir **1.000**, episode ≈11 decision, 100% sukses |

| Data | Run01 (A) | Run02 (B) |
|---|---|---|
| Waktu training (500k step) | 695 s (~11.6 menit) | 687 s (~11.5 menit) |
| Cumulative reward @10k | −0.838 | −0.484 |
| Cumulative reward @60k | +0.782 | +0.949 |
| Cumulative reward @500k | +0.945 (std 0.018) | +1.000 (std 0.000) |
| Step pertama reward > 0.8 | 70.000 | 50.000 |
| Episode length awal → akhir | 72.4 → 10.3 | 74.8 → 10.8 |
| Success rate | 100% (inference ONNX di Unity: 600/600 episode, 0 jatuh, 0 timeout) | ≈100% (reward 1.000 dengan std 0 → tidak ada episode jatuh/timeout di window akhir) |
| Perilaku | Awal: bergerak acak, sering jatuh. Akhir: langsung meluncur lurus ke target | Sama; sedikit lebih lambat di akhir (10.8 vs 10.3 decision) |

![Perbandingan reward](results/reward_comparison.png)

### Analisis Training A vs B

- **Reward akhir B lebih tinggi bukan berarti B lebih baik.** Tanpa step penalty, reward maksimum B adalah tepat +1, sedangkan A selalu dikurangi ~0.055 (≈55 step fisika × 0.001). Angka reward antar-run dengan desain reward berbeda **tidak bisa dibandingkan langsung**; yang dibandingkan adalah perilaku (success rate, panjang episode).
- **B belajar sedikit lebih cepat di awal** (reward > 0.8 di 50k vs 70k step). Tanpa penalty, sinyal +1 tidak "dikotori" penalty, sehingga gradien awal lebih jelas.
- **Panjang episode hampir sama** (10.3 vs 10.8 decision). Artinya untuk tugas ini step penalty hanya memberi efek kecil terhadap kecepatan, karena **gamma 0.99 sudah mendorong agent menyelesaikan tugas cepat** (reward +1 yang didapat lebih cepat nilainya lebih besar setelah didiskon). Step penalty tetap memberi keunggulan tipis: agent A ~5% lebih cepat.
- Kedua agent mencapai 100% success. Tidak ada tanda reward hacking: panjang episode turun bersamaan dengan reward naik, dan pada inference agent bergerak langsung ke target.

### Catatan Eksperimen 2 (opsional)
Konfigurasi `config/MoveToTarget_BigPenalty.yaml` (step_penalty −0.05) sudah disiapkan tetapi belum dijalankan. Prediksi: episode timeout = 500 × −0.05 = −25 jauh lebih buruk dari jatuh (−1), sehingga agent berisiko belajar sengaja jatuh.

---

## 3. Jawaban Pertanyaan Analisis

**1. Fungsi `Agent` dalam Unity ML-Agents?**
`Agent` adalah class dasar yang menghubungkan GameObject dengan sistem learning. Class turunannya (`MoveToTargetAgent`) menentukan apa yang diamati (`CollectObservations`), apa yang dilakukan dengan action (`OnActionReceived`), kapan reward diberikan (`AddReward`), dan kapan episode berakhir/di-reset (`EndEpisode`, `OnEpisodeBegin`).

**2. Perbedaan Agent dan Environment?**
Agent adalah entitas yang mengambil keputusan (bola biru). Environment adalah dunia tempat agent berada beserta aturannya: arena, target, physics, kondisi menang/kalah, dan reset. Agent hanya mengendalikan action-nya sendiri; environment yang menentukan akibat action tersebut.

**3. Mengapa target diberikan sebagai posisi relatif?**
Agar policy belajar "target ada di arah mana dari saya", bukan menghafal koordinat absolut. Posisi relatif tetap bermakna di mana pun agent dan target berada, termasuk di TrainingArea lain yang posisi dunianya berbeda (parallel training), sehingga policy lebih mudah digeneralisasi.

**4. Mengapa velocity diberikan sebagai observation?**
Agent digerakkan dengan `AddForce`, jadi ia punya momentum. Tanpa velocity, agent tidak tahu apakah sedang meluncur cepat ke arah target atau menjauh, sehingga sulit mengerem dan sering kebablasan sampai jatuh. Velocity membuat state lebih lengkap (mendekati sifat Markov).

**5. Mengapa jumlah observation harus konsisten?**
Input neural network berukuran tetap (Space Size = 5). Jika jumlah atau urutan observation berubah antar step, input layer tidak cocok atau setiap neuron menerima arti yang berbeda-beda, sehingga policy tidak dapat belajar. ML-Agents juga akan memberi peringatan/pad/truncate jika ukuran tidak sesuai Behavior Parameters.

**6. Mengapa memakai Continuous Action?**
Gerakan di bidang XZ bersifat kontinu: agent bisa mendorong ke segala arah dengan besar gaya yang bervariasi (misalnya 0.3 ke kanan dan 0.8 ke depan). Discrete action hanya memberi pilihan terbatas (atas/bawah/kiri/kanan) sehingga gerakan lebih kasar.

**7. Fungsi `AddReward()`?**
Menambahkan nilai reward (positif atau negatif) ke reward agent pada step tersebut. Nilai ini dikumpulkan menjadi cumulative reward yang dimaksimalkan PPO.

**8. Fungsi `EndEpisode()`?**
Menandai episode selesai (sukses/gagal), mengirim pengalaman episode ke trainer, lalu memicu `OnEpisodeBegin()` untuk mereset posisi dan memulai episode baru.

**9. Akibat jika reward target terlalu kecil?**
Sinyal keberhasilan tenggelam oleh step penalty dan fall penalty. Misalnya reward target 0.1 sementara penalty selama episode bisa mencapai 0.5, maka mencapai target tetap menghasilkan return negatif; agent bisa saja belajar bahwa jatuh cepat (episode pendek) "lebih murah" daripada berusaha mencapai target.

**10. Akibat jika step penalty terlalu besar?**
Setiap step sangat merugikan, sehingga return hampir selalu sangat negatif dan variansinya besar. Agent bisa belajar strategi "bunuh diri": sengaja jatuh secepat mungkin karena −1 sekali lebih kecil kerugiannya dibanding −0.05 × ratusan step. Learning juga tidak stabil karena sinyal +1 target relatif kecil.

**11. Mengapa posisi target di-random?**
Agar agent tidak menghafal satu lintasan tetap ("selalu ke kanan atas"). Randomisasi memaksa policy menggunakan observation arah/jarak sehingga mampu mencapai target di posisi mana pun (generalisasi).

**12. Fungsi `Behavior Parameters`?**
Mendefinisikan "otak" agent: Behavior Name (dicocokkan dengan YAML), ukuran observation (5), spesifikasi action (2 continuous), model ONNX untuk inference, dan Behavior Type (Default/Heuristic/Inference).

**13. Fungsi `Decision Requester`?**
Meminta keputusan baru dari policy secara periodik (setiap 5 Academy step). Dengan Take Actions Between Decisions ON, action terakhir terus diterapkan di antara keputusan, sehingga gerakan halus dan komputasi policy lebih hemat.

**14. Perbedaan Default, Heuristic Only, Inference Only?**
- **Default**: jika trainer Python terhubung → training; jika tidak dan ada model → inference; jika tidak ada keduanya → heuristic.
- **Heuristic Only**: selalu memakai `Heuristic()` (input keyboard), untuk uji manual.
- **Inference Only**: selalu memakai model ONNX, tanpa trainer, tanpa belajar.

**15. Fungsi `Heuristic()`?**
Memberi action dari manusia (WASD) melalui jalur action yang sama dengan policy. Dipakai untuk memvalidasi environment (action mapping, collision, trigger, reset) sebelum training, sehingga kegagalan training tidak salah disalahkan ke PPO.

**16. Apa itu Policy?**
Fungsi (di sini neural network 2×128) yang memetakan observation ke action. Policy adalah "strategi" agent yang dipelajari selama training.

**17. Fungsi PPO?**
Proximal Policy Optimization memperbarui bobot policy berdasarkan pengalaman (observation, action, reward) agar action yang menghasilkan return lebih tinggi lebih mungkin dipilih. Perubahan policy dibatasi (clipping, `epsilon: 0.2`) supaya tiap update tidak terlalu jauh dari policy lama, sehingga training stabil.

**18. Perbedaan training dan inference?**
Training: Python trainer aktif, policy diperbarui terus memakai reward, Behavior Type Default, menghasilkan `.onnx`. Inference: model `.onnx` dipakai apa adanya di Unity, tanpa Python, bobot tidak berubah, reward tidak dipakai untuk belajar.

**19. Mengapa reward tinggi belum tentu behavior benar?**
Reward hanyalah proxy dari tujuan desainer. Agent memaksimalkan angka reward, bukan "niat" kita. Jika desain reward punya celah, agent bisa mendapat reward tinggi dengan perilaku yang tidak diinginkan. Karena itu agent harus diamati secara visual.

**20. Apa itu reward hacking?**
Kondisi ketika agent menemukan cara memperoleh reward yang tidak sesuai tujuan desainer, misalnya mondar-mandir mendekat-menjauh target untuk mengumpulkan reward "mendekat" berulang kali tanpa pernah menyentuh target. Contoh di praktikum ini yang dicegah: spawn bertumpuk dengan target memberi +1 tanpa usaha (dicegah dengan `minSpawnDistance`).

---

## 4. Kesimpulan

Perilaku agent tidak diprogram dengan aturan IF-THEN, melainkan muncul dari desain observation (arah, jarak, velocity), action (2 continuous force), reward (+1/−1/−0.001), dan episode (reset acak, Max Step 500). PPO mengubah pengalaman tersebut menjadi policy yang dapat diekspor sebagai ONNX dan dijalankan di Unity tanpa Python (Inference Only).
