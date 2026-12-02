# FGDS PyTorch API

## Overview

`torch.cuda.fgds` is the PyTorch Python API for FGDS. It lets PyTorch read and write files directly against GPU memory, bypassing the host-side bounce buffer. It is intended for checkpoint I/O, model loading, and large tensor save/load workloads.

The API mirrors PyTorch's built-in `torch.cuda.gds` (the cuFile / NVIDIA GDS path): naming and usage are kept consistent to make migration and performance comparison straightforward.

This page is a quick overview and quick start. For the full integration and verification procedure, the design of `fgds_torch.py`, and exact demo/benchmark commands, see [`../pytorch-fgds/README.md`](../pytorch-fgds/README.md).

## Mapping to the GDS API

| Capability | `torch.cuda.gds` | `torch.cuda.fgds` |
| --- | --- | --- |
| Register GPU memory | `gds_register_buffer` | `fgds_register_buffer` |
| Deregister GPU memory | `gds_deregister_buffer` | `fgds_deregister_buffer` |
| File object | `GdsFile(path, flags)` | `FgdsFile(path, flags, device_id)` |
| Write GPU memory to file | `GdsFile.save_storage` | `FgdsFile.save_storage` |
| Read file into GPU memory | `GdsFile.load_storage` | `FgdsFile.load_storage` |
| Runtime availability check | `gds.is_available()` | `fgds.is_available()` |

Points to keep in mind:

- `FgdsFile` takes an extra `device_id` argument that identifies the GPU used for the I/O.
- Buffers used for I/O must first be registered with `fgds_register_buffer`, and must be 64 KiB-aligned with a length that is a positive multiple of 64 KiB. An `FgdsFile` must be created on the same device before registering.
- Sessions are per device: multiple `FgdsFile` objects on the same `device_id` share one FGDS session, while different devices are independent and can run in parallel.

## Requirements

The FGDS stack must be available: a loadable `libfgds.so` (which also needs `liburing` at runtime), the `fgdsfs` kernel module, and a filesystem that supports `O_DIRECT`. Python >= 3.8 is required. See [`../pytorch-fgds/README.md`](../pytorch-fgds/README.md) for the full list.

## Integrating into PyTorch

`torch.cuda.fgds` only needs a loadable `libfgds.so`; the separate `fgds` Python package is not required.

1. Copy `pytorch-fgds/fgds_torch.py` to `torch/cuda/fgds.py` in the PyTorch source tree.
2. Add `from . import fgds` to `torch/cuda/__init__.py`.

You can then use `from torch.cuda import fgds` from Python.

To confirm the edits landed in the installed PyTorch (the wheels), use the verification script in [`../pytorch-fgds/README.md`](../pytorch-fgds/README.md#verify-the-integration).

## Minimal Example

The example below writes a GPU buffer to a file, reads it back into another GPU buffer, and verifies that they match:

```python
import os
import torch
from torch.cuda import fgds   # without PyTorch integration: import fgds_torch as fgds

assert fgds.is_available(), "libfgds.so is not available"

device_id = 0
path = "/data/fgds_demo.bin"

n = 64 * 1024  # 64 KiB, satisfies the FGDS alignment requirement
src = torch.arange(n, dtype=torch.uint8, device=f"cuda:{device_id}")
dst = torch.empty_like(src)

with fgds.FgdsFile(path, os.O_CREAT | os.O_RDWR, device_id=device_id) as f:
    fgds.fgds_register_buffer(src.untyped_storage())
    fgds.fgds_register_buffer(dst.untyped_storage())
    try:
        f.save_storage(src.untyped_storage(), offset=0)
        f.load_storage(dst.untyped_storage(), offset=0)
    finally:
        fgds.fgds_deregister_buffer(dst.untyped_storage())
        fgds.fgds_deregister_buffer(src.untyped_storage())

print(torch.equal(src, dst))  # True
```

## Contents of `pytorch-fgds/`

- `fgds_torch.py`: the FGDS PyTorch API implementation; once integrated it becomes `torch.cuda.fgds`.
- `example/checkpoint_demo.py`: a checkpoint read/write example (correctness-oriented; serializes on the CPU side).
- `benchmark/`: scripts comparing the FGDS, GDS (cuFile), and POSIX I/O paths.
- `README.md`: the detailed reference for integration, design, demo, and benchmark arguments.

See [`../pytorch-fgds/README.md`](../pytorch-fgds/README.md) for the checkpoint demo, benchmark descriptions, and exact run commands.
