# TEST HARNESS ONLY (not part of the package): limit PyTorch's GPU memory to GPU_MEM_CAP_GIB, so a run on a larger
# card fails out of memory exactly where an A100 80 GB would. Loaded by Python at start-up via PYTHONPATH.
import os
_cap = float(os.environ.get("GPU_MEM_CAP_GIB", "0") or 0)
if _cap > 0:
    try:
        import torch
        if torch.cuda.is_available():
            _tot = torch.cuda.get_device_properties(0).total_memory / 2**30
            torch.cuda.set_per_process_memory_fraction(min(1.0, _cap / _tot), 0)
            print(f"[test harness] GPU memory capped to {_cap} GiB of {_tot:.1f} GiB", flush=True)
    except Exception as _e:
        print(f"[test harness] GPU memory cap NOT applied: {_e}", flush=True)
