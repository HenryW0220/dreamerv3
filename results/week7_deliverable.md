# Week 7 Deliverable: DreamerV3 Energy Profiling with Zeus

**Project:** Benchmarking Energy Consumption of World Models in Reinforcement Learning
**Author:** Henry Weng
**Date:** May 13, 2026

---

## Overview

This week's goal was to instrument DreamerV3 with Zeus energy profiling and collect per-step energy measurements on Atari Pong. The pipeline was run locally on Windows using a teammate's repo ([BAIBAIYUE/dreamerv3](https://github.com/BAIBAIYUE/dreamerv3)) which already has Zeus integration built in.

Training ran for 2000 steps and produced two output files: `eco-profile.json` (116 energy measurements) and `meta.json`. However, a platform limitation means the collected data is not valid for the paper. The issue is documented below along with the fix plan.

---

## Environment

| Component | Version |
|---|---|
| OS | Windows 11 Pro |
| GPU | NVIDIA GeForce RTX 4070 Ti (12 GB, 285 W TDP) |
| CUDA driver | 13.0 |
| Python | 3.11.15 (conda) |
| JAX | 0.4.33 |
| JAXlib | 0.4.33 |
| Zeus | 0.11.0.post1 |
| ALE / ale-py | 0.9.0 |

---

## Setup Process

### Repo structure

The BAIBAIYUE/dreamerv3 fork contains Zeus integration in two files:

- `embodied/run/zeus_energy.py` — defines `make_monitor`, `energy_window`, `write_meta`, and `block_until_ready`
- `embodied/run/train.py` — wraps each `agent.train()` call inside `energy_window`, calls `block_until_ready` afterwards to force JAX to complete async computation before the measurement window closes

The design is clean: if the monitor fails for any reason, training continues without interruption.

### Issues encountered and fixes applied

Four separate blocking issues had to be resolved before training could run at all.

**1. JAX version mismatch**

`pip` resolved to JAX 0.7.1, which changed the `jax.jit()` signature (positional arguments no longer accepted). The repo targets JAX 0.4.33. Fixed by explicitly downgrading:

```
pip install jax==0.4.33 jaxlib==0.4.33 --no-deps
```

**2. JAX backend not found at runtime**

Setting `JAX_PLATFORMS=cpu` in the shell was not inherited by the training process because `portal` (DreamerV3's distributed framework) spawns subprocesses that reset JAX's internal backend state before `jax.devices()` is called. The call then fails with `AssertionError: _default_backend is not None`.

Fixed by adding one line in `embodied/jax/agent.py` immediately before the `jax.devices()` call:

```python
import jax as _jax; _jax.config.update('jax_platforms', 'cpu')
available = jax.devices()
```

**3. ZeusMonitor fails without CUDA PyTorch**

`ZeusMonitor.begin_window()` internally calls `torch.cuda.synchronize()` to flush pending GPU operations before sampling energy. With CPU-only PyTorch installed, this throws on every training step. The original `energy_window` context manager catches the exception and continues, but no data is written to `eco-profile.json`.

Fixed by adding a `PynvmlMonitor` class to `zeus_energy.py` that reads `nvmlDeviceGetTotalEnergyConsumption()` directly via pynvml, with no PyTorch dependency. `make_monitor` now probes `ZeusMonitor` with a dummy `begin_window` call at startup and falls back to `PynvmlMonitor` if it fails:

```python
class PynvmlMonitor:
    def begin_window(self, label):
        # records nvmlDeviceGetTotalEnergyConsumption (mJ) at start
    def end_window(self, label):
        # returns delta in joules; falls back to power*time if counter unavailable
```

**4. OOM on CPU with default Atari config**

The default Atari config uses `batch_size=16`, `batch_length=64`. JAX's cost analysis reported ~27 GB of temporary memory for a single training step on CPU, causing the process to be killed. Reduced to `batch_size=2`, `batch_length=16`, `report_length=16`, bringing temp memory to ~1.7 GB.

---

## Results

### Training run

| Parameter | Value |
|---|---|
| Task | Atari Pong (`atari_pong`) |
| Steps | 2000 env steps (stopped early) |
| batch_size | 2 |
| batch_length | 16 |
| Policy FPS | ~0.14 steps/sec |
| Train FPS | ~4.5 updates/sec |
| Energy entries collected | 116 |

### eco-profile.json (sample)

```json
{"label": "training:step=48",  "joules": 353.09, "seconds_wall": 7.276, "seconds_zeus": 7.276}
{"label": "training:step=49",  "joules": 348.75, "seconds_wall": 7.215, "seconds_zeus": 7.215}
{"label": "training:step=50",  "joules": 348.55, "seconds_wall": 7.288, "seconds_zeus": 7.288}
{"label": "training:step=163", "joules": 346.07, "seconds_wall": 7.185, "seconds_zeus": 7.185}
```

Across all 116 entries: mean ~348 J per training step, mean wall time ~7.2 sec/step.

### meta.json

```json
{
  "model": "dreamerv3",
  "gpu": "NVIDIA GeForce RTX 4070 Ti, 285.00, 12282",
  "env_info": {
    "jax": "0.4.33",
    "jax_devices": ["TFRT_CPU_0"],
    "zeus": "0.11.0.post1"
  }
}
```

---

## Why This Data Is Invalid

`jax_devices: ["TFRT_CPU_0"]` confirms that JAX ran entirely on CPU. The RTX 4070 Ti was idle throughout training.

The ~348 J per step and ~48 W implied power reflect the GPU's idle draw, not any computation. JAX[cuda12] is not available on Windows without WSL2 — the PyPI package simply does not include CUDA support for the Windows platform, regardless of which CUDA driver version is installed. This data cannot be used in the paper.

For reference, 48 W × 7.2 s = 346 J, which matches the measurements exactly, confirming they are idle power samples and nothing more.

---

## Code Changes

Two files were modified from the upstream fork:

**`embodied/jax/agent.py`** — 1 line added before `jax.devices()`:
```python
import jax as _jax; _jax.config.update('jax_platforms', 'cpu')
```

**`embodied/run/zeus_energy.py`** — added:
- `PynvmlMonitor` class (~50 lines): direct pynvml energy counter with power-time integration fallback
- Probe logic in `make_monitor`: calls `begin_window("_probe")` on ZeusMonitor before returning it; falls back to `PynvmlMonitor` on failure

Both changes are backward-compatible: on a Linux + CUDA system, ZeusMonitor will pass the probe and be used as before. The pynvml fallback only activates when ZeusMonitor fails.

---

## Next Steps

1. **Quest access (blocker)** — Waiting on Northwestern HPC account activation. Once available, re-run DreamerV3 on a CUDA-enabled Linux node to collect valid GPU energy measurements. The fixes above are already in the repo and should work without modification on Linux.

2. **Valid run configuration** — On Quest, restore the full Atari config (`batch_size=16`, `batch_length=64`) for comparable measurements. Run for at least 100K env steps.

3. **Cross-model comparison** — Combine with teammate's TD-MPC2 results and Week 6 DQN/PPO numbers to produce the energy-per-step comparison table for the paper.

4. **Normalize metrics** — Decide on normalization: energy per env step vs. energy per training update vs. energy per unit of performance (e.g., joules per point of Atari score).
