#!/usr/bin/env python3
"""Train Mini-VGG or ResNet-20 on CIFAR-100 and export for cnnrun on the 486.

  python train.py --model minivgg
  python train.py --model resnet20

Outputs in ./out_<model>/:
  MODEL.BIN    op list + float32 weights (batch norm folded into convs)
  TEST.BIN     first N CIFAR-100 test records (CIFAR binary format)
  EXPECT.BIN   PyTorch predictions for those N images (1 byte each)
  model.pt     trained PyTorch weights (for later optimization work)
"""
import argparse
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "cifar100")
MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)
REC = 3074  # coarse label, fine label, 3072 pixels (R, G, B planes)


# ----------------------------------------------------------------- data
def load_cifar(name):
    raw = np.fromfile(os.path.join(DATA, name), dtype=np.uint8).reshape(-1, REC)
    labels = raw[:, 1].astype(np.int64)                  # fine label (100 classes)
    imgs = raw[:, 2:].reshape(-1, 3, 32, 32)
    return raw, imgs, labels


def normalize(imgs_u8, dev):
    x = torch.from_numpy(imgs_u8).to(dev).float() / 255.0
    m = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    return (x - m) / s


def augment(x):
    """random crop (pad 4) + horizontal flip, done on the GPU"""
    b = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    oy = torch.randint(0, 9, (b,), device=x.device)
    ox = torch.randint(0, 9, (b,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (oy[:, None] + ar)[:, None, :, None]
    cols = (ox[:, None] + ar)[:, None, None, :]
    bi = torch.arange(b, device=x.device)[:, None, None, None]
    ci = torch.arange(3, device=x.device)[None, :, None, None]
    out = xp[bi, ci, rows, cols]
    flip = torch.rand(b, device=x.device) < 0.5
    out[flip] = out[flip].flip(3)
    return out


# --------------------------------------------------------------- models
def conv_bn(cin, cout, stride=1, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
                         nn.BatchNorm2d(cout))


class MiniVGG(nn.Module):
    def __init__(self, ncls=100):
        super().__init__()
        cfg = [32, 32, "M", 64, 64, "M", 128, 128, "M"]
        layers, cin = [], 3
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [conv_bn(cin, v), nn.ReLU()]
                cin = v
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(128 * 4 * 4, ncls)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = conv_bn(cin, cout, stride)
        self.c2 = conv_bn(cout, cout)
        self.proj = conv_bn(cin, cout, stride, k=1) if (stride != 1 or cin != cout) else None

    def forward(self, x):
        y = F.relu(self.c1(x))
        y = self.c2(y)
        sc = self.proj(x) if self.proj is not None else x
        return F.relu(y + sc)


class ResNet20(nn.Module):
    def __init__(self, ncls=100):
        super().__init__()
        self.stem = conv_bn(3, 16)
        blocks, cin = [], 16
        for cout, stride in [(16, 1), (32, 2), (64, 2)]:
            for i in range(3):
                blocks.append(Block(cin, cout, stride if i == 0 else 1))
                cin = cout
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(64, ncls)

    def forward(self, x):
        x = F.relu(self.stem(x))
        x = self.blocks(x)
        return self.fc(x.mean((2, 3)))


# ------------------------------------------------------- export format
OP_CONV, OP_MAXPOOL, OP_ADD, OP_GAP, OP_FC = 1, 2, 3, 4, 5


def fold(cb):
    """fold BatchNorm into the preceding bias-free conv -> (weight, bias)"""
    conv, bn = cb[0], cb[1]
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * scale.view(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * scale
    return w.detach().float().cpu(), b.detach().float().cpu(), conv.stride[0], conv.padding[0]


class Emitter:
    """builds the op list; buffer 0 holds the input image"""
    def __init__(self, nbufs=5):
        self.ops, self.nbufs = [], nbufs

    def free(self, *busy):
        for i in range(self.nbufs):
            if i not in busy:
                return i
        raise RuntimeError("out of buffers")

    def conv(self, src, cb, c, h, relu, busy=()):
        w, b, s, p = fold(cb)
        dst = self.free(src, *busy)
        k = w.shape[2]
        cout = w.shape[0]
        self.ops.append(dict(t=OP_CONV, i=[src, dst, c, cout, h, k, s, p, int(relu)], w=w, b=b))
        return dst, cout, (h + 2 * p - k) // s + 1

    def maxpool(self, src, c, h):
        dst = self.free(src)
        self.ops.append(dict(t=OP_MAXPOOL, i=[src, dst, c, h]))
        return dst, c, h // 2

    def add(self, a, b, c, h, relu):
        dst = self.free(a, b)
        self.ops.append(dict(t=OP_ADD, i=[a, b, dst, c, h, int(relu)]))
        return dst

    def gap(self, src, c, h):
        dst = self.free(src)
        self.ops.append(dict(t=OP_GAP, i=[src, dst, c, h]))
        return dst

    def fc(self, src, lin, relu=False):
        dst = self.free(src)
        w = lin.weight.detach().float().cpu()
        b = lin.bias.detach().float().cpu()
        self.ops.append(dict(t=OP_FC, i=[src, dst, w.shape[1], w.shape[0], int(relu)], w=w, b=b))
        return dst


def build_ops(model):
    e = Emitter()
    cur, c, h = 0, 3, 32
    if isinstance(model, MiniVGG):
        mods = list(model.features)
        for m in mods:
            if isinstance(m, nn.Sequential):
                cur, c, h = e.conv(cur, m, c, h, relu=True)
            elif isinstance(m, nn.MaxPool2d):
                cur, c, h = e.maxpool(cur, c, h)
        e.fc(cur, model.fc)
    else:
        cur, c, h = e.conv(cur, model.stem, c, h, relu=True)
        for blk in model.blocks:
            y, c2, h2 = e.conv(cur, blk.c1, c, h, relu=True, busy=(cur,))
            y, c2, h2 = e.conv(y, blk.c2, c2, h2, relu=False, busy=(cur,))
            if blk.proj is not None:
                sc, _, _ = e.conv(cur, blk.proj, c, h, relu=False, busy=(y,))
            else:
                sc = cur
            cur = e.add(y, sc, c2, h2, relu=True)
            c, h = c2, h2
        cur = e.gap(cur, c, h)
        e.fc(cur, model.fc)
    return e.ops


def run_ops(ops, x):
    """reference run of the op list in PyTorch (mirrors cnnrun.c)"""
    bufs = {0: x}
    for op in ops:
        t, a = op["t"], op["i"]
        if t == OP_CONV:
            y = F.conv2d(bufs[a[0]], op["w"], op["b"], stride=a[6], padding=a[7])
            bufs[a[1]] = F.relu(y) if a[8] else y
        elif t == OP_MAXPOOL:
            bufs[a[1]] = F.max_pool2d(bufs[a[0]], 2)
        elif t == OP_ADD:
            y = bufs[a[0]] + bufs[a[1]]
            bufs[a[2]] = F.relu(y) if a[5] else y
        elif t == OP_GAP:
            bufs[a[1]] = bufs[a[0]].mean((2, 3))
        elif t == OP_FC:
            y = F.linear(bufs[a[0]].flatten(1), op["w"], op["b"])
            bufs[a[1]] = F.relu(y) if a[4] else y
    return bufs[ops[-1]["i"][1]]


def write_model(path, ops, ncls):
    flat = []
    with open(path, "wb") as f:
        f.write(b"CNNF")
        f.write(struct.pack("<6I", 1, len(ops), 5, 3, 32, ncls))
        f.write(struct.pack("<6f", *MEAN, *STD))
        for op in ops:
            f.write(struct.pack("<I", op["t"]))
            f.write(struct.pack("<%dI" % len(op["i"]), *op["i"]))
            if "w" in op:
                for arr in (op["w"], op["b"]):
                    a = arr.numpy().astype("<f4").ravel()
                    f.write(a.tobytes())
                    flat.append(a)
    flat = np.concatenate(flat)
    s = 0.0
    for v in flat:          # sequential sum, same order as cnnrun.c
        s += float(v)
    return flat.size, s


def macs_of(ops):
    total = 0
    for op in ops:
        a = op["i"]
        if op["t"] == OP_CONV:
            ho = (a[4] + 2 * a[7] - a[5]) // a[6] + 1
            total += a[3] * ho * ho * a[2] * a[5] * a[5]
        elif op["t"] == OP_FC:
            total += a[2] * a[3]
    return total


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["minivgg", "resnet20"], required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n", type=int, default=100, help="test images to export for the 486")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(HERE, "out_" + args.model)
    os.makedirs(out, exist_ok=True)

    _, tr_img, tr_lbl = load_cifar("train.bin")
    te_raw, te_img, te_lbl = load_cifar("test.bin")
    xtr, ytr = normalize(tr_img, dev), torch.from_numpy(tr_lbl).to(dev)
    xte, yte = normalize(te_img, dev), torch.from_numpy(te_lbl).to(dev)

    model = (MiniVGG() if args.model == "minivgg" else ResNet20()).to(dev)
    print(f"{args.model}: {sum(p.numel() for p in model.parameters())} parameters, device {dev}")

    bs = 128
    steps = (len(xtr) + bs - 1) // bs
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, epochs=args.epochs, steps_per_epoch=steps)

    def evaluate():
        model.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, len(xte), 1000):
                correct += (model(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum().item()
        return 100.0 * correct / len(xte)

    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(augment(xtr[idx])), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        msg = f"epoch {ep + 1:2d}: loss {tot / len(xtr):.3f}  ({time.time() - t0:.1f}s)"
        if (ep + 1) % 5 == 0 or ep + 1 == args.epochs:
            msg += f"  test acc {evaluate():.2f}%"
        print(msg)

    model.eval()
    model.cpu()
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))

    # --- export + self-check: the op list must reproduce the model ---
    ops = build_ops(model)
    n = min(args.n, len(te_img))
    xs = normalize(te_img[:n], "cpu")
    with torch.no_grad():
        ref = model(xs)
        mine = run_ops(ops, xs)
    err = (ref - mine).abs().max().item()
    agree = (ref.argmax(1) == mine.argmax(1)).float().mean().item()
    print(f"\nexport self-check: max |logit diff| {err:.2e}, prediction agreement {agree * 100:.1f}%")
    if err > 1e-3:
        raise SystemExit("EXPORT CHECK FAILED - do not deploy")

    nw, cks = write_model(os.path.join(out, "MODEL.BIN"), ops, 100)
    te_raw[:n].tofile(os.path.join(out, "TEST.BIN"))
    preds = ref.argmax(1).numpy().astype(np.uint8)
    preds.tofile(os.path.join(out, "EXPECT.BIN"))

    print(f"MODEL.BIN: {len(ops)} ops, {nw} floats, ~{macs_of(ops) / 1e6:.1f}M MACs/image, checksum {cks:.6f}")
    print(f"exported {n} test images; PyTorch accuracy on them: {(preds == te_lbl[:n]).mean() * 100:.2f}%")
    print("image 0 logits (first 10):", " ".join(f"{v:.4f}" for v in ref[0, :10].tolist()))


if __name__ == "__main__":
    main()
