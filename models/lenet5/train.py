#!/usr/bin/env python3
"""Train LeNet-5 (ReLU / max-pool variant) on MNIST and export for the 486.

Outputs (in ./out/, uppercase names):
  WEIGHTS.BIN   "LEN5" + uint32 count + float32 weights (little-endian)
  TEST_IMG.IDX  first N test images (IDX format)
  TEST_LBL.IDX  first N test labels (IDX format)
  EXPECT.BIN    PyTorch's predictions for those N images (1 byte each)
"""
import argparse
import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "mnist")


def load_idx(name):
    with open(os.path.join(DATA, name), "rb") as f:
        data = f.read()
    magic = struct.unpack(">I", data[:4])[0]
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


class LeNet5(nn.Module):
    # Must match lenet5.c exactly
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)   # 28 -> 28, pool -> 14
        self.conv2 = nn.Conv2d(6, 16, 5)             # 14 -> 10, pool -> 5
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def to_tensor(imgs):
    return torch.from_numpy(imgs.astype(np.float32) / 255.0).unsqueeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--n", type=int, default=200, help="test images to export for the 486")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)

    xtr = to_tensor(load_idx("train-images-idx3-ubyte"))
    ytr = torch.from_numpy(load_idx("train-labels-idx1-ubyte").astype(np.int64))
    xte_raw = load_idx("t10k-images-idx3-ubyte")
    yte_raw = load_idx("t10k-labels-idx1-ubyte")
    xte = to_tensor(xte_raw)
    yte = torch.from_numpy(yte_raw.astype(np.int64))

    model = LeNet5()
    nparams = sum(p.numel() for p in model.parameters())
    print(f"LeNet-5: {nparams} parameters")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bs = 64

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        total = 0.0
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            acc = (model(xte).argmax(1) == yte).float().mean().item()
        print(f"epoch {ep + 1}: loss {total / len(xtr):.4f}, test acc {acc * 100:.2f}%")

    # --- weights, in the exact order lenet5.c reads them ---
    params = [model.conv1.weight, model.conv1.bias,
              model.conv2.weight, model.conv2.bias,
              model.fc1.weight, model.fc1.bias,
              model.fc2.weight, model.fc2.bias,
              model.fc3.weight, model.fc3.bias]
    flat = np.concatenate([p.detach().numpy().astype("<f4").ravel() for p in params])
    with open(os.path.join(args.out, "WEIGHTS.BIN"), "wb") as f:
        f.write(b"LEN5")
        f.write(struct.pack("<I", flat.size))
        f.write(flat.tobytes())
    s = 0.0
    for v in flat:
        s += float(v)
    print(f"\nWEIGHTS.BIN: {flat.size} floats, checksum {s:.6f}")

    # --- test subset + PyTorch's own predictions ---
    n = min(args.n, len(xte_raw))
    with open(os.path.join(args.out, "TEST_IMG.IDX"), "wb") as f:
        f.write(struct.pack(">IIII", 0x00000803, n, 28, 28))
        f.write(xte_raw[:n].tobytes())
    with open(os.path.join(args.out, "TEST_LBL.IDX"), "wb") as f:
        f.write(struct.pack(">II", 0x00000801, n))
        f.write(yte_raw[:n].tobytes())
    with torch.no_grad():
        logits = model(xte[:n])
    preds = logits.argmax(1).numpy().astype(np.uint8)
    with open(os.path.join(args.out, "EXPECT.BIN"), "wb") as f:
        f.write(preds.tobytes())

    print(f"exported {n} test images; PyTorch accuracy on them: {(preds == yte_raw[:n]).mean() * 100:.2f}%")
    print("image 0 logits:", " ".join(f"{v:.4f}" for v in logits[0].tolist()))


if __name__ == "__main__":
    main()
