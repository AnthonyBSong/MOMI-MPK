"""Run a Qwen3 driver script in-process and record wall time + GPU memory.

Requires: env from scripts/setup/env.sh, 1 GPU. Normally called by run_config.py:
    python run_measured.py --script qwen3_driver.py --metrics metrics.json -- <driver args...>
The driver writes task_graph_0.json / kernel_0.cu into the cwd.

Memory sources recorded:
  * torch allocator peak (max_memory_allocated / max_memory_reserved)
    -> weights, KV cache, torch activations; does NOT see MPK's cudaMalloc buffers
  * device-level used memory (cudaMemGetInfo) after the run, with demo globals
    still alive -> includes MPK cudaMalloc'd intermediates and shuffled weights
run_config.py additionally samples nvidia-smi every 100 ms for a timeline.
"""
import argparse
import json
import os
import sys
import time

import torch

UPSTREAM_DEMO = os.path.join(os.environ["MIRAGE_HOME"], "demo", "qwen3", "demo.py")


def gib(x):
    return round(x / 2**30, 4)


def guard_profiler_export(raw_path):
    """Save the raw MPK profiler buffer before export, and keep an export
    failure from killing the run. On the A100, MPK's exporter crashes with
    KeyError((12, 0)) because the scheduler kernel overwrites the buffer header;
    scripts/analysis/export_profiler_trace.py re-exports the saved buffer."""
    from mirage.mpk import profiler_persistent as pp

    def wrap(fn, save):
        def inner(buf, file_name):
            if save:
                torch.save(buf.cpu(), raw_path)
            try:
                fn(buf, file_name)
            except Exception as e:  # noqa: BLE001
                print(f"PROFILER EXPORT FAILED ({fn.__name__}): {e!r}")
        return inner

    pp.export_to_perfetto_trace = wrap(pp.export_to_perfetto_trace, save=True)
    pp.export_to_csv = wrap(pp.export_to_csv, save=False)


def record_shuffled_names():
    """PersistentKernel.shuffle_tensors does not add its output to _tensor_names; record it here."""
    from mirage.mpk.persistent_kernel import PersistentKernel

    orig = PersistentKernel.shuffle_tensors

    def shuffle_tensors(self, inputs, shuffled_dim, num_groups, name=None):
        t = orig(self, inputs, shuffled_dim, num_groups, name)
        self.__dict__.setdefault("_limo_shuffled_names", {})[t.guid] = name
        return t

    PersistentKernel.shuffle_tensors = shuffle_tensors


def save_tensor_guids(mpk, path):
    """MPK names every tensor it allocates or attaches; the annotated graph only has guids."""
    if path and mpk is not None and hasattr(mpk, "_tensor_names"):
        names = dict(mpk._tensor_names)
        names.update(getattr(mpk, "_limo_shuffled_names", {}))
        with open(path, "w") as f:
            json.dump({str(g): n for g, n in sorted(names.items())}, f, indent=1)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--metrics", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--profiler-raw", default=None, help="torch.save the raw profiler buffer here")
    p.add_argument("--script", default=UPSTREAM_DEMO, help="driver to run (default: upstream demo.py)")
    p.add_argument("--tensor-guids", default=None,
                   help="write MPK's tensor guid -> name map (PersistentKernel._tensor_names) here")
    args, demo_args = p.parse_known_args()
    if demo_args and demo_args[0] == "--":
        demo_args = demo_args[1:]
    if args.profiler_raw:
        guard_profiler_export(args.profiler_raw)
    if args.tensor_guids:
        record_shuffled_names()

    sys.path.insert(0, os.path.join(os.environ["MIRAGE_HOME"], "demo", "qwen3"))
    sys.argv = [args.script] + demo_args

    torch.cuda.init()
    free0, total = torch.cuda.mem_get_info()
    t0 = time.time()
    # Run with an explicit globals dict (instead of runpy) so the PersistentKernel object is
    # still reachable when the driver fails, e.g. when nvcc rejects the generated kernel.
    ns = {"__name__": "__main__", "__file__": args.script}
    try:
        with open(args.script) as f:
            exec(compile(f.read(), args.script, "exec"), ns)
    finally:
        save_tensor_guids(ns.get("mpk"), args.tensor_guids)
    torch.cuda.synchronize()
    wall = time.time() - t0
    free1, _ = torch.cuda.mem_get_info()

    metrics = {
        "label": args.label,
        "script": args.script,
        "demo_args": demo_args,
        "wall_time_s": round(wall, 2),
        "gpu_name": torch.cuda.get_device_name(0),
        "device_total_gib": gib(total),
        "device_used_before_gib": gib(total - free0),
        "device_used_after_run_gib": gib(total - free1),
        "torch_max_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "torch_max_reserved_gib": gib(torch.cuda.max_memory_reserved()),
        "torch_allocated_end_gib": gib(torch.cuda.memory_allocated()),
    }
    model = ns.get("model")
    if model is not None:
        n_bytes = sum(t.numel() * t.element_size() for t in model.parameters())
        metrics["model_param_gib"] = gib(n_bytes)
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print("METRICS", json.dumps(metrics))


if __name__ == "__main__":
    main()
