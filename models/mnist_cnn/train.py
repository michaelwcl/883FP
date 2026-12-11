#!/usr/bin/env python3
"""Train a tiny MNIST CNN and export weights + a test subset for the 486.

Outputs (in ./dos/, 8.3 names for DOS):
  WEIGHTS.BIN   "CNN1" + uint32 count + float32 weights (little-endian)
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


def load_idx(path):
    with open(path, "rb") as f:
        data = f.read()
    magic = struct.unpack(">I", data[:4])[0]
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


class Net(nn.Module):
    # Must match cnn.c exactly
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 5)    # 28 -> 24, pool -> 12
        self.conv2 = nn.Conv2d(8, 16, 5)   # 12 -> 8,  pool -> 4
        self.fc = nn.Linear(16 * 4 * 4, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc(x.flatten(1))


def to_tensor(imgs):
    return torch.from_numpy(imgs.astype(np.float32) / 255.0).unsqueeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n", type=int, default=1000, help="test images to export for the 486")
    ap.add_argument("--out", default="dos")
    args = ap.parse_args()

    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)

    xtr = to_tensor(load_idx("../../data/mnist/train-images-idx3-ubyte"))
    ytr = torch.from_numpy(load_idx("../../data/mnist/train-labels-idx1-ubyte").astype(np.int64))
    xte_raw = load_idx("../../data/mnist/t10k-images-idx3-ubyte")
    yte_raw = load_idx("../../data/mnist/t10k-labels-idx1-ubyte")
    xte = to_tensor(xte_raw)
    yte = torch.from_numpy(yte_raw.astype(np.int64))
    print(f"train {tuple(xtr.shape)}, test {tuple(xte.shape)}")

    model = Net()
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

    # --- export weights in the exact order cnn.c reads them ---
    params = [model.conv1.weight, model.conv1.bias,
              model.conv2.weight, model.conv2.bias,
              model.fc.weight, model.fc.bias]
    flat = np.concatenate([p.detach().numpy().astype("<f4").ravel() for p in params])
    with open(os.path.join(args.out, "WEIGHTS.BIN"), "wb") as f:
        f.write(b"CNN1")
        f.write(struct.pack("<I", flat.size))
        f.write(flat.tobytes())
    s = 0.0
    for v in flat:          # sequential sum, same order as cnn.c
        s += float(v)
    print(f"\nWEIGHTS.BIN: {flat.size} floats, checksum {s:.6f}")

    # --- export test subset + PyTorch's own predictions ---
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

    sub_acc = (preds == yte_raw[:n]).mean() * 100
    print(f"exported {n} test images; PyTorch accuracy on them: {sub_acc:.2f}%")
    print("image 0 logits:", " ".join(f"{v:.4f}" for v in logits[0].tolist()))
    print(f"\nfiles in ./{args.out}/ -> copy to the 486 with CNN.EXE and DOS4GW.EXE")


if __name__ == "__main__":
    main()
