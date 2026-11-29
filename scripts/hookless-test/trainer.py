"""An unmodified training loop: no Hibernus, no pause point. The hookless test dumps it with CRIU
at a random moment and checks that the restored run prints the same losses as an uninterrupted one.

--sync-every 1 reads the loss after every step, so the CPU waits on the GPU each step. A larger
value lets the CPU queue several steps of GPU work ahead, so a dump finds more work in flight.
"""
import argparse
import os

import torch

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--width", type=int, default=4096)
parser.add_argument("--depth", type=int, default=6)
parser.add_argument("--batch", type=int, default=4096)
parser.add_argument("--sync-every", type=int, default=1)
args = parser.parse_args()

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
device = torch.device("cuda")

layers = []
for _ in range(args.depth):
    layers += [torch.nn.Linear(args.width, args.width), torch.nn.GELU()]
model = torch.nn.Sequential(*layers, torch.nn.Linear(args.width, 1)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)
data = torch.Generator().manual_seed(1)

print(f"pid {os.getpid()} params {sum(p.numel() for p in model.parameters())}", flush=True)
pending = []
for step in range(1, args.steps + 1):
    x = torch.randn(args.batch, args.width, generator=data).to(device, non_blocking=True)
    y = x[:, :8].sum(dim=1, keepdim=True).sin()
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    pending.append((step, loss.detach()))
    if step % args.sync_every == 0 or step == args.steps:
        for s, l in pending:
            print(f"step {s} loss {l.item()!r}", flush=True)
        pending.clear()
print("done", flush=True)
