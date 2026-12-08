# GC14_MLAgents_MoveToTarget_PPO — cara menjalankan

## Buka project
Unity Hub → Add → pilih folder `~/UnityProjects/GC14_MLAgents_MoveToTarget_PPO` (Unity 6000.6.0f1).

> Project sengaja diletakkan di luar `~/Documents` karena folder Documents tersinkron iCloud
> dan banyak file di project lama berstatus "dataless" (belum terunduh), yang membuat Unity hang.

## Isi penting
- `Assets/Scenes/MLAgents_MoveToTarget.unity` — 1 arena (heuristic test / training editor / inference)
- `Assets/Scenes/MLAgents_MoveToTarget_Parallel.unity` — 8 arena (parallel training)
- `Assets/Prefabs/TrainingArea.prefab`
- `Assets/Scripts/MoveToTargetAgent.cs`
- `Assets/Scripts/Editor/P14SceneBuilder.cs` — menu **Tools → P14 ML-Agents**
- `config/*.yaml` — konfigurasi PPO
- `results/` — hasil training (onnx, log TensorBoard)

## Menu Tools → P14 ML-Agents
1. Build Scenes + Prefab — membuat ulang scene & prefab dari nol
2. Build Standalone Player (macOS) — untuk training tanpa membuka editor
3. Assign Model + Inference Only — pasang `Assets/Models/MoveToTarget.onnx`
4. Set Behavior Type = Default (training)
5. Set Behavior Type = Heuristic Only (WASD)

## Heuristic test (Langkah 16)
Menu 5 → buka scene utama → Play → WASD/panah.

## Training dari editor (Langkah 19–20)
```bash
conda activate mlagents
cd ~/UnityProjects/GC14_MLAgents_MoveToTarget_PPO
mlagents-learn config/MoveToTarget.yaml --run-id=MoveToTarget_Run03
```
Menu 4 (Default) → tekan Play saat terminal meminta.

## Training dari build (lebih cepat, tanpa editor)
```bash
mlagents-learn config/MoveToTarget.yaml --env=Builds/MoveToTarget/MoveToTarget.app --run-id=MoveToTarget_Run01 --no-graphics
```

## Grafik reward
```bash
tensorboard --logdir results
```
Buka http://localhost:6006 → `Environment/Cumulative Reward`.

## Inference (Langkah 22–24)
Model sudah dipasang (Behavior Type = Inference Only). Buka scene utama → Play, tanpa Python.

## Catatan environment Python
`mlagents` 1.1.0 di Mac Apple Silicon butuh: `conda install -c conda-forge grpcio=1.48.2`,
`pip install "setuptools<70" torch==2.2.2` (setuptools baru tidak punya `pkg_resources`).
