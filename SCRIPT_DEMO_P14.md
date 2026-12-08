# Script Demo Praktikum 14 — ML-Agents MoveToTarget (PPO) — Versi Ringkas

**Durasi:** ±4 menit + tanya jawab\
**Tanpa terminal, tanpa training live.**

| Orang | Bagian | Durasi |
|---|---|---|
| **Orang 1** | Tunjukkan hasil: agen bergerak sendiri | ±1 menit |
| **Orang 2** | Cara kerja: observation, action, reward | ±1,5 menit |
| **Orang 3** | Bukti: grafik reward + perbandingan A vs B | ±1,5 menit |

> Ganti "Orang 1/2/3" dengan nama masing-masing. **[LAYAR]** = yang ditampilkan/diklik, teks biasa = yang diucapkan.

---

## Persiapan (5 menit sebelum demo)

1. Buka project `GC14_MLAgents_MoveToTarget_PPO` di Unity, buka scene `Assets/Scenes/MLAgents_MoveToTarget.unity`.
2. Klik **Tools → P14 ML-Agents → 3. Assign Model + Inference Only** (supaya agen jalan pakai model, bukan WASD).
3. Tekan Play sekali untuk mengecek bola bergerak sendiri, lalu Stop.
4. Buka di tab terpisah: `Assets/Scripts/MoveToTargetAgent.cs` dan gambar `results/reward_comparison.png`.

---

## Orang 1 — Hasil (±1 menit)

**[LAYAR]** Scene terbuka, belum Play.

"Selamat pagi/siang. Kami kelompok … akan mendemokan Praktikum 14: agen yang belajar bergerak ke target menggunakan Reinforcement Learning dengan algoritma PPO di Unity ML-Agents.

Di arena ini ada tiga objek: lantai, bola biru sebagai agen, dan silinder kuning sebagai target. Tugas agen: sampai ke target tanpa jatuh dari lantai."

**[LAYAR]** Tekan **Play**. Biarkan bola mencapai target beberapa kali.

"Sekarang tidak ada yang mengontrol. Agen bergerak sendiri menggunakan model `.onnx` hasil training. Setiap kali sampai, target dan agen dipindah ke posisi acak, dan agen tetap bisa menemukannya. Artinya agen benar-benar belajar, bukan menghafal satu posisi."

**[LAYAR]** Stop. Serahkan ke Orang 2.

---

## Orang 2 — Cara Kerja (±1,5 menit)

**[LAYAR]** Buka `MoveToTargetAgent.cs`, scroll ke `CollectObservations`.

"Agen belajar dari tiga hal.

**Pertama, observation** — apa yang agen lihat. Ada 5 angka: arah ke target (x dan z), jarak ke target, dan kecepatan agen (x dan z)."

**[LAYAR]** Scroll ke `OnActionReceived`.

"**Kedua, action** — apa yang bisa agen lakukan. Ada 2 angka kontinu antara −1 sampai 1: dorongan ke arah X dan ke arah Z."

**[LAYAR]** Tunjuk baris `AddReward`.

"**Ketiga, reward** — nilai yang memberi tahu agen benar atau salah:

- +1 kalau sampai ke target,
- −1 kalau jatuh dari lantai,
- −0,001 setiap langkah, supaya agen terdorong mencari jalan tercepat.

Satu episode selesai kalau agen sampai, jatuh, atau sudah 500 step."

**[LAYAR]** Serahkan ke Orang 3.

---

## Orang 3 — Bukti (±1,5 menit)

**[LAYAR]** Buka `results/reward_comparison.png`.

"Ini grafik hasil training kami selama 500 ribu step.

Grafik kiri adalah reward. Di awal reward-nya −0,84, artinya agen masih sering jatuh. Sekitar step 70 ribu reward sudah di atas 0,8, dan di akhir training stabil di 0,945.

Grafik kanan adalah panjang episode: turun dari sekitar 72 menjadi 10 langkah keputusan. Artinya agen makin cepat sampai ke target.

Model akhirnya kami uji di Unity: berhasil 600 dari 600 episode, tidak pernah jatuh.

Kami juga membandingkan dua training. Training A memakai penalti per langkah, Training B tanpa penalti. Keduanya berhasil belajar, karena tugas ini memang sederhana. Penalti per langkah tetap berguna untuk mendorong agen memilih jalur terpendek, terutama di arena yang lebih sulit.

Terima kasih, kami siap menerima pertanyaan."

---

## Kalau ditanya (jawaban singkat)

| Pertanyaan | Jawab |
|---|---|
| Bisa dikontrol manual? | Bisa, lewat mode Heuristic (menu 5) pakai WASD. Itu untuk mengecek action sebelum training. |
| Config PPO-nya apa? | `config/MoveToTarget.yaml`: learning rate 0,0003, batch 1024, buffer 10240, 500 ribu step. |
| Training berapa lama? | ±11,5 menit, pakai 8 arena paralel dari build standalone. |
| Kenapa simpel? | Ini kasus dasar dari modul untuk memastikan alur RL benar. Pengembangannya bisa ditambah rintangan atau target bergerak. |
| Kalau bola tidak bergerak saat Play? | Klik lagi menu **3. Assign Model + Inference Only**, lalu Play ulang. |
