#!/usr/bin/env python3
"""
Copyright (c) 2025-2026 KylinSoft Co., Ltd.

SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Stage-1 checkpoint I/O benchmark: FGDS GPU-direct vs pageable CPU staging vs torch.save.

The CPU staging baseline uses pageable (non-pinned) host buffers, aligned with
the POSIX path in scripts/micro.py, so the checkpoint comparison reflects the same
GPU->pageable-host->disk staging cost.

This is a demo-grade performance proof, not a production benchmark. It covers a
single contiguous uint8 payload and the checkpoint data plane only.

Examples:
  # All defaults: path=/data/ckpt_bench, size=2048 MiB, rounds=3, warmup=1,
  # baselines=torch,posix, mode=both, no JSON.
  python3 pytorch-fgds/benchmark/bench_checkpoint_io.py

  # 4 GiB payload with a custom prefix, export JSON.
  python3 pytorch-fgds/benchmark/bench_checkpoint_io.py \
      --path /data/ckpt_bench_4g --size-mb 4096 \
      --json /tmp/ckpt_bench_4g.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

if not (__name__ == "__main__" and any(arg in ("-h", "--help") for arg in sys.argv[1:])):
    import torch

from common import cuda_tensors_equal_chunked

ALIGN = 64 * 1024
MIB = 1024 * 1024
GIB = 1024 ** 3
IO_CHUNK_BYTES = 64 * MIB


class AlignedStaging:
    """A 64 KiB-aligned GPU storage with a 64 KiB-multiple length."""

    def __init__(self, nbytes: int, device: str) -> None:
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        nbytes = _round_up(nbytes, ALIGN)
        self.raw = torch.empty(nbytes + ALIGN, dtype=torch.uint8, device=device)
        base = self.raw.untyped_storage()
        offset = (-base.data_ptr()) % ALIGN
        self.storage = base[offset:offset + nbytes]
        self.view = torch.as_strided(self.raw, (nbytes,), (1,), offset)

        if not isinstance(self.storage, torch.UntypedStorage):
            raise RuntimeError("UntypedStorage slicing is not supported by this PyTorch build")
        if self.storage.data_ptr() != base.data_ptr() + offset:
            raise RuntimeError("UntypedStorage slicing did not preserve the expected address")
        if self.storage.data_ptr() % ALIGN != 0:
            raise RuntimeError(
                f"staging address is not {ALIGN}-byte aligned: {self.storage.data_ptr():#x}"
            )
        if self.storage.nbytes() != nbytes:
            raise RuntimeError(
                f"staging length is {self.storage.nbytes()}, expected {nbytes}"
            )
        if self.view.data_ptr() != self.storage.data_ptr():
            raise RuntimeError("staging tensor view does not start at the storage base")

    @property
    def nbytes(self) -> int:
        return self.storage.nbytes()


class BenchPaths:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.fgds = prefix + ".fgds"
        self.cpu = prefix + ".cpu"
        self.torch = prefix + ".torch"


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _load_fgds_module() -> Any:
    try:
        from torch.cuda import fgds

        return fgds
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import fgds_torch as fgds

        return fgds


def _load_torch_checkpoint(path: str, device_id: int) -> Any:
    try:
        return torch.load(
            path,
            map_location=f"cuda:{device_id}",
            weights_only=True,
        )
    except TypeError:
        return torch.load(path, map_location=f"cuda:{device_id}", weights_only=False)


def _fadvise(fd: int) -> bool:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except OSError:
        return False


def _evict_page_cache(path: str, enabled: bool) -> bool:
    if not enabled or not os.path.exists(path):
        return False
    fd = os.open(path, os.O_RDONLY)
    try:
        return _fadvise(fd)
    finally:
        os.close(fd)


def _pwrite_all(fd: int, buffer: memoryview, length: int, offset: int) -> None:
    done = 0
    while done < length:
        if hasattr(os, "pwritev"):
            wrote = os.pwritev(fd, [buffer[done:length]], offset + done)
        else:
            os.lseek(fd, offset + done, os.SEEK_SET)
            wrote = os.writev(fd, [buffer[done:length]])
        if wrote <= 0:
            raise RuntimeError(f"direct write failed at offset {offset + done}")
        done += wrote


def _pread_all(fd: int, buffer: memoryview, length: int, offset: int) -> None:
    done = 0
    while done < length:
        if hasattr(os, "preadv"):
            got = os.preadv(fd, [buffer[done:length]], offset + done)
        else:
            os.lseek(fd, offset + done, os.SEEK_SET)
            got = os.readv(fd, [buffer[done:length]])
        if got <= 0:
            raise EOFError(f"direct read returned {got} at offset {offset + done}")
        done += got


def _pageable_aligned(nbytes: int) -> tuple[torch.Tensor, torch.Tensor, memoryview]:
    raw = torch.empty(nbytes + ALIGN, dtype=torch.uint8)
    raw_np = raw.numpy()
    offset = (-raw_np.ctypes.data) % ALIGN
    host_np = raw_np[offset:offset + nbytes]
    host = torch.from_numpy(host_np)
    if host.data_ptr() % ALIGN != 0:
        raise RuntimeError(
            f"pageable buffer is not {ALIGN}-byte aligned: {host.data_ptr():#x}"
        )
    return raw, host, memoryview(host_np)


def _generate_source(view: torch.Tensor, device: str, seed: int) -> None:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    total = view.numel()
    for offset in range(0, total, IO_CHUNK_BYTES):
        count = min(IO_CHUNK_BYTES, total - offset)
        view[offset:offset + count].copy_(
            torch.randint(
                0,
                256,
                (count,),
                dtype=torch.uint8,
                device=device,
                generator=generator,
            )
        )


def _gpu_sha256(tensor: torch.Tensor, chunk: int = IO_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    total = tensor.numel()
    for offset in range(0, total, chunk):
        count = min(chunk, total - offset)
        digest.update(tensor[offset:offset + count].cpu().numpy().tobytes())
    return digest.hexdigest()


def _file_sha256(path: str, chunk: int = IO_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _fsync_path(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _stats(samples: list[float], payload_bytes: int) -> dict[str, Any] | None:
    if not samples:
        return None
    median_s = statistics.median(samples)
    return {
        "median_s": median_s,
        "min_s": min(samples),
        "max_s": max(samples),
        "mean_s": statistics.fmean(samples),
        "stdev_s": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "gib_s": payload_bytes / GIB / median_s if median_s > 0 else 0.0,
        "samples_s": list(samples),
    }


def _merge_stats(
    out: dict[str, Any],
    direction: str,
    registration: str,
    samples: list[float],
    payload_bytes: int,
) -> None:
    stats = _stats(samples, payload_bytes)
    if stats is None:
        return
    out[f"{direction}_{registration}"] = stats


def _reset_dst(dst: AlignedStaging) -> None:
    dst.view.fill_(0xA5)
    torch.cuda.synchronize()


def _fgds_write_once(file: Any, src: AlignedStaging) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    file.save_storage(src.storage, offset=0)
    os.fsync(file.fd)
    return time.perf_counter() - started


def _fgds_read_once(file: Any, dst: AlignedStaging, evict_path: str, evict: bool) -> float:
    _reset_dst(dst)
    _evict_page_cache(evict_path, evict)
    started = time.perf_counter()
    file.load_storage(dst.storage, offset=0)
    torch.cuda.synchronize()
    return time.perf_counter() - started


def _measure_fgds_steady(
    ctx: SimpleNamespace,
    do_write: bool,
    do_read: bool,
    rounds: int,
    warmup: int,
) -> dict[str, Any]:
    fgds = ctx.fgds
    out: dict[str, Any] = {}
    write_samples: list[float] = []
    read_samples: list[float] = []

    flags = os.O_CREAT | os.O_RDWR | (os.O_TRUNC if do_write else 0)
    file = fgds.FgdsFile(ctx.paths.fgds, flags, device_id=ctx.device_id)
    try:
        fgds.fgds_register_buffer(ctx.src.storage)
        try:
            if do_read:
                fgds.fgds_register_buffer(ctx.dst.storage)
            try:
                for _ in range(warmup):
                    if do_write:
                        _fgds_write_once(file, ctx.src)
                    if do_read:
                        _fgds_read_once(file, ctx.dst, ctx.paths.fgds, ctx.evict)
                for _ in range(rounds):
                    if do_write:
                        write_samples.append(_fgds_write_once(file, ctx.src))
                    if do_read:
                        read_samples.append(
                            _fgds_read_once(file, ctx.dst, ctx.paths.fgds, ctx.evict)
                        )
            finally:
                if do_read:
                    fgds.fgds_deregister_buffer(ctx.dst.storage)
        finally:
            fgds.fgds_deregister_buffer(ctx.src.storage)
    finally:
        file.close()

    _merge_stats(out, "write", "steady", write_samples, ctx.payload_bytes)
    _merge_stats(out, "read", "steady", read_samples, ctx.payload_bytes)
    return out


def _measure_fgds(
    ctx: SimpleNamespace,
    do_write: bool,
    do_read: bool,
    rounds: int,
    warmup: int,
) -> dict[str, Any]:
    return _measure_fgds_steady(ctx, do_write, do_read, rounds, warmup)


def _cpu_open(path: str, truncate: bool, payload_bytes: int) -> int:
    flags = os.O_CREAT | os.O_RDWR | os.O_DIRECT
    if truncate:
        flags |= os.O_TRUNC
    fd = os.open(path, flags, 0o644)
    if truncate:
        os.ftruncate(fd, payload_bytes)
    return fd


def _cpu_write_chunks(
    fd: int,
    src: AlignedStaging,
    host_w: torch.Tensor,
    mv_w: memoryview,
    payload_bytes: int,
    chunk_bytes: int,
) -> None:
    for offset in range(0, payload_bytes, chunk_bytes):
        count = min(chunk_bytes, payload_bytes - offset)
        host_w[:count].copy_(src.view[offset:offset + count])
        _pwrite_all(fd, mv_w, count, offset)


def _cpu_write_all(
    fd: int,
    src: AlignedStaging,
    host_w: torch.Tensor,
    mv_w: memoryview,
    payload_bytes: int,
    chunk_bytes: int,
) -> None:
    _cpu_write_chunks(fd, src, host_w, mv_w, payload_bytes, chunk_bytes)
    os.fsync(fd)


def _cpu_read_all(
    fd: int,
    dst: AlignedStaging,
    host_r: torch.Tensor,
    mv_r: memoryview,
    payload_bytes: int,
    chunk_bytes: int,
) -> None:
    for offset in range(0, payload_bytes, chunk_bytes):
        count = min(chunk_bytes, payload_bytes - offset)
        _pread_all(fd, mv_r, count, offset)
        dst.view[offset:offset + count].copy_(host_r[:count])
    torch.cuda.synchronize()


def _measure_cpu_steady(
    ctx: SimpleNamespace,
    do_write: bool,
    do_read: bool,
    rounds: int,
    warmup: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    write_samples: list[float] = []
    read_samples: list[float] = []

    raw_w, host_w, mv_w = _pageable_aligned(ctx.chunk_bytes)
    raw_r, host_r, mv_r = _pageable_aligned(ctx.chunk_bytes)
    fd = _cpu_open(ctx.paths.cpu, truncate=do_write, payload_bytes=ctx.payload_bytes)
    try:
        for _ in range(warmup):
            if do_write:
                _cpu_write_all(
                    fd, ctx.src, host_w, mv_w, ctx.payload_bytes, ctx.chunk_bytes
                )
            if do_read:
                _reset_dst(ctx.dst)
                _evict_page_cache(ctx.paths.cpu, ctx.evict)
                _cpu_read_all(
                    fd, ctx.dst, host_r, mv_r, ctx.payload_bytes, ctx.chunk_bytes
                )
        for _ in range(rounds):
            if do_write:
                torch.cuda.synchronize()
                started = time.perf_counter()
                _cpu_write_chunks(
                    fd, ctx.src, host_w, mv_w, ctx.payload_bytes, ctx.chunk_bytes
                )
                os.fsync(fd)
                write_samples.append(time.perf_counter() - started)
            if do_read:
                _reset_dst(ctx.dst)
                _evict_page_cache(ctx.paths.cpu, ctx.evict)
                started = time.perf_counter()
                _cpu_read_all(
                    fd, ctx.dst, host_r, mv_r, ctx.payload_bytes, ctx.chunk_bytes
                )
                read_samples.append(time.perf_counter() - started)
    finally:
        os.close(fd)
        mv_w.release()
        mv_r.release()
        del raw_w, raw_r

    _merge_stats(out, "write", "steady", write_samples, ctx.payload_bytes)
    _merge_stats(out, "read", "steady", read_samples, ctx.payload_bytes)
    return out


def _measure_cpu(
    ctx: SimpleNamespace,
    do_write: bool,
    do_read: bool,
    rounds: int,
    warmup: int,
) -> dict[str, Any]:
    return _measure_cpu_steady(ctx, do_write, do_read, rounds, warmup)


def _torch_write_once(ctx: SimpleNamespace) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    torch.save({"payload": ctx.src.view}, ctx.paths.torch)
    _fsync_path(ctx.paths.torch)
    return time.perf_counter() - started


def _torch_read_once(ctx: SimpleNamespace) -> tuple[float, Any]:
    _evict_page_cache(ctx.paths.torch, ctx.evict)
    torch.cuda.synchronize()
    started = time.perf_counter()
    loaded = _load_torch_checkpoint(ctx.paths.torch, ctx.device_id)
    torch.cuda.synchronize()
    return time.perf_counter() - started, loaded


def _measure_torch(
    ctx: SimpleNamespace,
    do_write: bool,
    do_read: bool,
    rounds: int,
    warmup: int,
) -> tuple[dict[str, Any], Any]:
    out: dict[str, Any] = {}
    write_samples: list[float] = []
    read_samples: list[float] = []
    last_loaded: Any = None

    for _ in range(warmup):
        if do_write:
            _torch_write_once(ctx)
        if do_read:
            _, last_loaded = _torch_read_once(ctx)

    for _ in range(rounds):
        if do_write:
            write_samples.append(_torch_write_once(ctx))
        if do_read:
            read_s, last_loaded = _torch_read_once(ctx)
            read_samples.append(read_s)

    _merge_stats(out, "write", "cold", write_samples, ctx.payload_bytes)
    _merge_stats(out, "read", "cold", read_samples, ctx.payload_bytes)
    return out, last_loaded


def _verify_fgds(ctx: SimpleNamespace, do_read: bool) -> dict[str, bool]:
    result = {"file_sha256": _file_sha256(ctx.paths.fgds) == ctx.src_sha256}
    if do_read:
        result["tensor_equal"] = cuda_tensors_equal_chunked(ctx.src.view, ctx.dst.view)
    return result


def _verify_cpu(ctx: SimpleNamespace, do_read: bool) -> dict[str, bool]:
    result = {"file_sha256": _file_sha256(ctx.paths.cpu) == ctx.src_sha256}
    if do_read:
        result["tensor_equal"] = cuda_tensors_equal_chunked(ctx.src.view, ctx.dst.view)
    return result


def _verify_torch(ctx: SimpleNamespace, loaded: Any) -> dict[str, bool]:
    if loaded is None:
        loaded = _load_torch_checkpoint(ctx.paths.torch, ctx.device_id)
        torch.cuda.synchronize()
    payload = loaded.get("payload") if isinstance(loaded, dict) else None
    if payload is None:
        return {"tensor_equal": False}
    return {"tensor_equal": cuda_tensors_equal_chunked(ctx.src.view, payload)}


def _speedup(fgds_stats: dict[str, Any] | None, base_stats: dict[str, Any] | None) -> float | None:
    if not fgds_stats or not base_stats:
        return None
    fgds_s = fgds_stats["median_s"]
    base_s = base_stats["median_s"]
    if fgds_s <= 0:
        return None
    return base_s / fgds_s


def _latency_reduction(speedup: float | None) -> float | None:
    if speedup is None or speedup <= 0:
        return None
    return (1.0 - 1.0 / speedup) * 100.0


def _pick_registration(results: dict[str, Any], path: str) -> str | None:
    path_results = results.get(path)
    if not path_results:
        return None
    if any(key.endswith("_cold") for key in path_results):
        return "cold"
    if any(key.endswith("_steady") for key in path_results):
        return "steady"
    return None


def _compare(
    results: dict[str, Any],
    baseline_path: str,
    directions: list[str],
) -> dict[str, Any] | None:
    fgds_reg = _pick_registration(results, "fgds")
    base_reg = _pick_registration(results, baseline_path)
    if fgds_reg is None or base_reg is None:
        return None

    compare: dict[str, Any] = {}
    speedups: list[float] = []
    for direction in directions:
        fgds_stats = results["fgds"].get(f"{direction}_{fgds_reg}")
        base_stats = results[baseline_path].get(f"{direction}_{base_reg}")
        speedup = _speedup(fgds_stats, base_stats)
        if speedup is None:
            continue
        speedups.append(speedup)
        compare[f"{direction}_speedup"] = speedup
        compare[f"{direction}_latency_reduction_pct"] = _latency_reduction(speedup)

    if not speedups:
        return None

    compare["fgds_registration"] = fgds_reg
    compare["baseline_registration"] = base_reg

    if "write" in directions and "read" in directions:
        fgds_write = results["fgds"].get(f"write_{fgds_reg}")
        fgds_read = results["fgds"].get(f"read_{fgds_reg}")
        base_write = results[baseline_path].get(f"write_{base_reg}")
        base_read = results[baseline_path].get(f"read_{base_reg}")
        if fgds_write and fgds_read and base_write and base_read:
            fgds_round_trip = fgds_write["median_s"] + fgds_read["median_s"]
            base_round_trip = base_write["median_s"] + base_read["median_s"]
            compare["round_trip_speedup"] = base_round_trip / fgds_round_trip
    return compare


def _print_stats(path: str, results: dict[str, Any]) -> None:
    for key, stats in results.items():
        direction = key.split("_", 1)[0]
        print(
            f"[{path:5s}] {direction.upper():5s} "
            f"median={stats['median_s'] * 1000:9.3f} ms  "
            f"min={stats['min_s'] * 1000:9.3f} ms  "
            f"max={stats['max_s'] * 1000:9.3f} ms  "
            f"stdev={stats['stdev_s'] * 1000:8.3f} ms  "
            f"{stats['gib_s']:6.3f} GiB/s"
        )


def _print_compare(label: str, compare: dict[str, Any] | None) -> None:
    if compare is None:
        print(f"{label}: not available")
        return
    for direction in ("write", "read"):
        speedup = compare.get(f"{direction}_speedup")
        if speedup is None:
            continue
        reduction = compare.get(f"{direction}_latency_reduction_pct")
        print(
            f"{direction.upper():5s} {label} speedup = {speedup:.2f}x "
            f"(latency {reduction:+.1f}%)"
        )
    round_trip = compare.get("round_trip_speedup")
    if round_trip is not None:
        print(f"ROUND-TRIP {label} speedup = {round_trip:.2f}x")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage-1 checkpoint I/O benchmark: FGDS GPU-direct vs CPU staging vs torch.save"
    )
    parser.add_argument(
        "--path",
        default="/data/ckpt_bench",
        help="File prefix; creates .fgds, .cpu and .torch files (default: %(default)s)",
    )
    parser.add_argument("--size-mb", type=int, default=2048, help="Logical payload size in MiB")
    parser.add_argument(
        "--chunk-mb",
        type=int,
        default=64,
        help="Path B staging chunk in MiB (must be a multiple of 64 KiB)",
    )
    parser.add_argument("--device-id", type=int, default=0, help="CUDA device index")
    parser.add_argument(
        "--mode",
        choices=("write", "read", "both"),
        default="both",
        help="Measurement direction",
    )
    parser.add_argument(
        "--baseline",
        default="torch,posix",
        help="Comma-separated baselines to run: torch,posix",
    )
    parser.add_argument("--rounds", type=int, default=3, help="Formal rounds")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup rounds")
    parser.add_argument(
        "--evict-cache",
        choices=("always", "never"),
        default="always",
        help="Evict page cache before each read",
    )
    parser.add_argument("--json", default="", help="Write structured results to this path")
    parser.add_argument(
        "--keep-file",
        action="store_true",
        help="Keep benchmark files after the run",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.path:
        raise ValueError("--path must not be empty")
    if args.size_mb <= 0:
        raise ValueError("--size-mb must be positive")
    if args.chunk_mb <= 0:
        raise ValueError("--chunk-mb must be positive")
    if args.rounds < 1:
        raise ValueError("--rounds must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if (args.size_mb * MIB) % ALIGN != 0:
        raise ValueError("payload size must be a multiple of 64 KiB")
    if (args.chunk_mb * MIB) % ALIGN != 0:
        raise ValueError("--chunk-mb must be a multiple of 64 KiB")

    valid = {"torch", "posix"}
    baselines = [item.strip() for item in args.baseline.split(",") if item.strip()]
    if not baselines:
        raise ValueError("--baseline must contain at least one of: torch,posix")
    unknown = set(baselines) - valid
    if unknown:
        raise ValueError(f"unknown baseline(s): {', '.join(sorted(unknown))}")
    args.baselines = baselines


def _run(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device_count = torch.cuda.device_count()
    if not 0 <= args.device_id < device_count:
        raise RuntimeError(f"--device-id must be in [0, {device_count}), got {args.device_id}")
    torch.cuda.set_device(args.device_id)

    payload_bytes = args.size_mb * MIB
    chunk_bytes = args.chunk_mb * MIB
    paths = BenchPaths(args.path)
    parent = os.path.dirname(os.path.abspath(args.path)) or "."
    if not os.path.isdir(parent):
        raise RuntimeError(f"parent directory does not exist: {parent}")

    fgds = _load_fgds_module()

    device = f"cuda:{args.device_id}"
    src = AlignedStaging(payload_bytes, device)
    dst = AlignedStaging(payload_bytes, device)
    _generate_source(src.view, device, seed=0)
    torch.cuda.synchronize()
    src_sha256 = _gpu_sha256(src.view)

    ctx = SimpleNamespace(
        src=src,
        dst=dst,
        payload_bytes=payload_bytes,
        chunk_bytes=chunk_bytes,
        device_id=args.device_id,
        paths=paths,
        fgds=fgds,
        evict=args.evict_cache == "always",
        src_sha256=src_sha256,
    )

    do_write = args.mode in ("write", "both")
    do_read = args.mode in ("read", "both")
    directions = [name for name, enabled in (("write", do_write), ("read", do_read)) if enabled]

    results: dict[str, Any] = {"fgds": {}}
    if "posix" in args.baselines:
        results["cpu"] = {}
    if "torch" in args.baselines:
        results["torch"] = {}
    correctness: dict[str, Any] = {}
    last_torch_loaded: Any = None
    args.run_started = True

    if args.mode == "read":
        _measure_fgds(ctx, True, False, rounds=0, warmup=1)
        if "posix" in args.baselines:
            _measure_cpu(ctx, True, False, rounds=0, warmup=1)
        if "torch" in args.baselines:
            _measure_torch(ctx, True, False, rounds=0, warmup=1)

    fgds_results = _measure_fgds(ctx, do_write, do_read, args.rounds, args.warmup)
    results["fgds"].update(fgds_results)
    correctness["fgds"] = _verify_fgds(ctx, do_read)

    if "posix" in args.baselines:
        cpu_results = _measure_cpu(ctx, do_write, do_read, args.rounds, args.warmup)
        results["cpu"].update(cpu_results)
        correctness["cpu"] = _verify_cpu(ctx, do_read)

    if "torch" in args.baselines:
        # A/B are finished and verified; release the destination buffer so the
        # torch.load round does not need src + dst + loaded payload simultaneously.
        if hasattr(ctx, "dst"):
            del ctx.dst
            del dst
            torch.cuda.empty_cache()
        torch_results, last_torch_loaded = _measure_torch(
            ctx, do_write, do_read, args.rounds, args.warmup
        )
        results["torch"].update(torch_results)
        correctness["torch"] = _verify_torch(ctx, last_torch_loaded)

    if not results["fgds"]:
        raise RuntimeError("no FGDS results were produced")

    print("== Results ==")
    for path_name, display_name in (("fgds", "fgds"), ("cpu", "posix"), ("torch", "torch")):
        if results.get(path_name):
            _print_stats(display_name, results[path_name])
    print()

    print("== Comparison ==")
    vs_torch = _compare(results, "torch", directions) if "torch" in results else None
    vs_cpu = _compare(results, "cpu", directions) if "cpu" in results else None
    if vs_torch:
        _print_compare("vs_torch", vs_torch)
    if vs_cpu:
        _print_compare("vs_posix", vs_cpu)
    print()

    env = {
        "gpu": torch.cuda.get_device_name(args.device_id),
        "torch": torch.__version__,
        "kernel": platform.release(),
        "path": args.path,
        "evict_cache": args.evict_cache == "always",
    }
    config = {
        "payload_bytes": payload_bytes,
        "chunk_bytes": chunk_bytes,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "mode": args.mode,
        "baseline": args.baselines,
        "device_id": args.device_id,
    }
    notes = {
        "stage": "stage-1 demo",
        "headline_registration": _pick_registration(results, "fgds"),
        "speedup_scope": "vs_torch" if vs_torch else None,
        "vs_cpu_is_reference_only": True,
        "torch_registration_is_always_cold": True,
        "registration_scope": "FGDS and CPU staging are steady-only; torch is always cold",
        "cpu_staging": "pageable (non-pinned) host buffers, aligned with scripts/micro.py posix",
        "payload_semantics": "logical payload; torch.save file includes ZIP/pickle overhead",
        "evict_semantics": "posix_fadvise(DONTNEED) is best-effort, not a guarantee",
        "fgds_file_bytes": (
            os.path.getsize(paths.fgds) if os.path.exists(paths.fgds) else None
        ),
        "cpu_file_bytes": (
            os.path.getsize(paths.cpu)
            if "posix" in args.baselines and os.path.exists(paths.cpu)
            else None
        ),
        "torch_file_bytes": (
            os.path.getsize(paths.torch)
            if "torch" in args.baselines and os.path.exists(paths.torch)
            else None
        ),
    }
    document = {
        "env": env,
        "config": config,
        "results": results,
        "compare": {
            key: value
            for key, value in (("vs_torch", vs_torch), ("vs_posix", vs_cpu))
            if value is not None
        },
        "correctness": correctness,
        "notes": notes,
    }

    if args.json:
        json_path = os.path.abspath(args.json)
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
        print(f"JSON: {json_path}")

    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        _validate_args(args)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2

    try:
        return _run(args)
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        paths = BenchPaths(args.path)
        if not getattr(args, "keep_file", False) and getattr(args, "run_started", False):
            cleanup = [paths.fgds]
            if "posix" in getattr(args, "baselines", []):
                cleanup.append(paths.cpu)
            if "torch" in getattr(args, "baselines", []):
                cleanup.append(paths.torch)
            for path in cleanup:
                try:
                    os.remove(path)
                except OSError:
                    pass


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
