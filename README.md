# 883FP: Modern ML on an Intel i486

Code for "The glass ceiling of 33MHz" (CSCE 883 final project). Python scripts train and export
each model on a laptop; plain C engines run them on a 486 (Buildroot Linux, i486, musl) and
check every prediction against PyTorch.

## Setup
- `pip install -r requirements.txt` (tested with torch 2.15, transformers 5.2).
- An i486 musl cross-compiler (Buildroot, `BR2_x86_i486`). Set `CC=` if it is not at
  `486linux/buildroot/output/host/bin/i486-buildroot-linux-musl-gcc`.
- `data/mnist/`: the four MNIST IDX files. `data/cifar100/`: `train.bin`, `test.bin`,
  `fine_label_names.txt` from the CIFAR-100 binary release. SODA, WikiText-2 and GPT-2 are
  downloaded from Hugging Face.
- `build.sh nc` copies a build to the 486 via `tools/to486.sh` (set `HOST=`).
  Build the visualizers first: `sh viz/build.sh nc`.

## Reproduce
Run each step in the model's folder.

| Result | Laptop | On the 486 |
|---|---|---|
| Generic CNN | `python train.py --n 200; sh build.sh nc` | `cd /data/mnist_cnn; /data/bin/viz ./cnn` |
| LeNet-5 | `python train.py; sh build.sh nc` | `cd /data/lenet5; /data/bin/viz ./lenet5` |
| Mini VGG / ResNet-20 | `python train.py --model M; sh build.sh nc M` (M = `minivgg`, `resnet20`) | `cd /data/cifar100/M; /data/bin/viz ./cnnrun` |
| SODA-LLM 1-4 | `python prep.py; python train.py`, then `python export.py`, `export.py --int8`, `export.py --int8 --keep 0,7 --rank 32`, `distill.py train`, `distill.py export`; `sh build.sh nc M` (M = `base`, `base_q8`, `base_L2r32`, `distill_L2r32`) | `cd /data/chat/M; ./chatrun -v` |
| GPT-2 small | `python export.py --q4 --out out_q4; python export.py --fit --out out_fit; python ../tinystories/export_tok.py out_fit`, then `OUT=out_q4 DEST=/data/gpt2q4 sh build.sh nc` and `OUT=out_fit DEST=/data/gpt2fit sh build.sh nc` | `sh gpt2runs.sh` (paged, plain and fast kernels) |
| GPT-2 sweep and 4-bit analysis | `sweep.py`, `samples.py`, `q4eval.py`, `q4diag.py`, `q4wte.py`, `q4full.py` (laptop only) | |

`tools/runall.sh` runs all four image models under the visualizer on the 486.

## Results
- `results/486/`: run logs from the 486 (`cnnv0` = the generic CNN). Files ending `_dx2` and all `gpt2_*` logs are from the DX2-66; the others are from the DX-33.
- `results/laptop/`: SODA-LLM training and distillation logs, GPT-2 sweep and quantization outputs.

## Datasets
The datasets are not in this repo because they are too large for GitHub: the CIFAR-100 archive
(161MB) is over GitHub's 100MB file limit, and the prepared SODA training set is 369MB. SODA,
WikiText-2 and GPT-2 are downloaded from Hugging Face by the scripts. MNIST and CIFAR-100:

```
mkdir -p data/mnist data/cifar100
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -L https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz | gunzip > data/mnist/$f; done
curl -L https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz | tar xz --strip-components=1 -C data/cifar100
```
