"""Check a real CUDA forward, backward and optimizer step in an isolated wheel."""

import json
from pathlib import Path
import time

import torch


def main():
    if not torch.cuda.is_available():
        raise SystemExit(f"CUDA unavailable in {torch.__version__} (compiled CUDA {torch.version.cuda})")
    torch.manual_seed(4101)
    torch.cuda.reset_peak_memory_stats()
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 2)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    x = torch.randn(1024, 32, device="cuda")
    truth = torch.randn(1024, 2, device="cuda")
    before = time.perf_counter()
    start = None
    for _ in range(20):
        optimizer.zero_grad()
        loss = (model(x) - truth).square().mean()
        if start is None:
            start = float(loss.detach())
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    end = float(loss.detach())
    if not end < start or not all(p.is_cuda and torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("CUDA optimizer smoke check failed")
    result = dict(torch=torch.__version__, runtime_cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(), device_capability=torch.cuda.get_device_capability(),
                  total_mib=torch.cuda.get_device_properties(0).total_memory / 2**20,
                  peak_tensor_allocation_mib=torch.cuda.max_memory_allocated() / 2**20,
                  steps=20, loss_before=start, loss_after=end, wall_seconds=time.perf_counter()-before)
    out = Path(__file__).resolve().parents[1] / "artifacts/v3_hardware"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cuda_smoke.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
