import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from types import SimpleNamespace

try:
    from zeus.monitor import ZeusMonitor
except Exception:
    ZeusMonitor = None

try:
    import pynvml as _pynvml
    _pynvml.nvmlInit()
    _PYNVML_OK = True
except Exception:
    _PYNVML_OK = False


class PynvmlMonitor:
    """Direct pynvml energy monitor — no PyTorch CUDA required.

    Uses nvmlDeviceGetTotalEnergyConsumption (mJ counter, Pascal+).
    Falls back to power-time integration on older GPUs.
    """

    def __init__(self, gpu_indices):
        self._handles = {i: _pynvml.nvmlDeviceGetHandleByIndex(i) for i in gpu_indices}
        self._start = {}

    def _energy_mj(self, handle):
        try:
            return _pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        except _pynvml.NVMLError:
            # Fallback: read current power in mW, caller accumulates over time
            return None

    def begin_window(self, label):
        snapshot = {}
        for i, h in self._handles.items():
            e = self._energy_mj(h)
            snapshot[i] = {"energy_mj": e, "time": time.perf_counter()}
            if e is None:
                # power-integration fallback: record current draw
                try:
                    snapshot[i]["power_mw"] = _pynvml.nvmlDeviceGetPowerUsage(h)
                except Exception:
                    snapshot[i]["power_mw"] = 0
        self._start[label] = snapshot

    def end_window(self, label):
        if label not in self._start:
            return SimpleNamespace(total_energy=0.0, time=0.0)
        snap = self._start.pop(label)
        total_joules = 0.0
        total_time = 0.0
        for i, h in self._handles.items():
            start = snap.get(i, {})
            elapsed = time.perf_counter() - start.get("time", time.perf_counter())
            total_time = max(total_time, elapsed)
            e_end = self._energy_mj(h)
            e_start = start.get("energy_mj")
            if e_end is not None and e_start is not None:
                total_joules += (e_end - e_start) / 1000.0  # mJ -> J
            else:
                # power-time integration
                p_mw = start.get("power_mw", 0)
                total_joules += (p_mw / 1000.0) * elapsed  # mW*s -> J
        return SimpleNamespace(total_energy=total_joules, time=total_time)


def get_gpu_info():
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=name,power.limit,memory.total",
            "--format=csv,noheader,nounits",
        ]).decode().strip()
        return out
    except Exception as e:
        return f"nvidia-smi unavailable: {e}"


def get_env_info():
    info = {"python": sys.version}

    try:
        import jax
        info["jax"] = jax.__version__
        info["jax_devices"] = [str(x) for x in jax.devices()]
    except Exception as e:
        info["jax"] = f"unavailable: {e}"

    try:
        import zeus
        info["zeus"] = getattr(zeus, "__version__", "unknown")
    except Exception as e:
        info["zeus"] = f"unavailable: {e}"

    return info


def write_meta(logdir, model_name, env_name, task, script, args):
    os.makedirs(str(logdir), exist_ok=True)
    path = os.path.join(str(logdir), "meta.json")
    record = {
        "model": model_name,
        "env": env_name,
        "task": task,
        "script": script,
        "steps": int(getattr(args, "steps", -1)),
        "gpu": get_gpu_info(),
        "env_info": get_env_info(),
    }
    with open(path, "w") as f:
        json.dump(record, f, indent=2)


def block_until_ready(x=None):
    if x is None:
        return
    try:
        import jax
        leaves = jax.tree_util.tree_leaves(x)
        for leaf in leaves:
            if hasattr(leaf, "block_until_ready"):
                leaf.block_until_ready()
    except Exception:
        pass


def make_monitor(enabled=True, gpu_indices=(0,)):
    if not enabled:
        print("[zeus_energy] Energy monitor disabled.", flush=True)
        return None

    # Try ZeusMonitor first (accurate, requires CUDA PyTorch).
    # Probe it with a dummy begin/end_window to catch CUDA-less PyTorch failures
    # before training starts — otherwise every step would log an error.
    if ZeusMonitor is not None:
        try:
            mon = ZeusMonitor(gpu_indices=list(gpu_indices))
            mon.begin_window("_probe")
            mon.end_window("_probe")
            print("[zeus_energy] Using ZeusMonitor.", flush=True)
            return mon
        except Exception as e:
            print(f"[zeus_energy] ZeusMonitor failed ({e}); trying pynvml fallback.", flush=True)

    # Fallback: pynvml direct (no CUDA PyTorch needed)
    if _PYNVML_OK:
        try:
            mon = PynvmlMonitor(gpu_indices=list(gpu_indices))
            print("[zeus_energy] Using PynvmlMonitor fallback.", flush=True)
            return mon
        except Exception as e:
            print(f"[zeus_energy] PynvmlMonitor failed: {e}", flush=True)

    print("[zeus_energy] No energy monitor available.", flush=True)
    return None


@contextmanager
def energy_window(monitor, label, logfile):
    """Safe energy measurement window — training continues even if monitor fails."""
    if monitor is None:
        yield
        return

    measuring = False
    start_time = None

    try:
        monitor.begin_window(label)
        start_time = time.perf_counter()
        measuring = True
    except Exception as e:
        print(f"[zeus_energy] Failed to begin measurement {label}: {e}", flush=True)
        measuring = False

    try:
        yield
    finally:
        if measuring:
            try:
                duration_sec = time.perf_counter() - start_time
                measurement = monitor.end_window(label)

                record = {
                    "label": label,
                    "joules": float(measurement.total_energy),
                    "seconds_wall": float(duration_sec),
                    "seconds_zeus": float(getattr(measurement, "time", duration_sec)),
                }

                try:
                    os.makedirs(os.path.dirname(str(logfile)), exist_ok=True)
                except Exception:
                    pass

                with open(str(logfile), "a") as f:
                    json.dump(record, f)
                    f.write("\n")

            except Exception as e:
                print(f"[zeus_energy] Failed to end measurement {label}: {e}", flush=True)
