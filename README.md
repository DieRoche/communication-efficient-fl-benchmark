# Communication-Efficient Federated Learning Benchmark

## Abstract

Communication-efficient federated learning methods have been proposed to reduce the communication burden between clients and the server in bandwidth-constrained environments. These methods include quantization, sparsification, low-rank representations, and related compression strategies. However, reported communication savings are often not directly comparable because studies use different experimental settings and may exclude indices, masks, quantization parameters, metadata, downlink traffic, or the computational cost of encoding and reconstruction. Moreover, existing federated learning benchmarks standardize datasets, client partitions, algorithm implementations, or system-level execution, but they do not prescribe a compression-specific accounting protocol that can be applied consistently across different compression families. To address this gap, we propose a unified benchmark for communication-efficient federated learning. The benchmark measures accuracy, uplink and downlink communication cost, transmitted payload, compression ratio, reconstruction cost, and computational overhead. It evaluates representative methods from quantization, sparsification, and low-rank compression under a common experimental setting. The results show that nominal sparsity or bit width does not necessarily represent the effective communication cost and that method rankings depend on whether bidirectional payloads and reconstruction overhead are included. The proposed protocol complements general-purpose federated learning benchmark suites by standardizing the measurement and reporting of compression costs. By standardizing the evaluation procedure and reporting criteria, this work provides a clearer basis for comparing existing methods and for assessing future communication-efficient strategies in federated learning.

## Repository layout

Each method is a standalone project with its own entry point, configuration
style and Python environment. The projects are compared through one shared
experimental protocol; they do not import each other.

```text
.
├── fedavg/      FedAvg and FedGTS (plain PyTorch)          python main.py
├── fedqclip/    FedQClip, quantization (plain PyTorch)     python FedQClip.py
├── flocora/     FLoCoRA, low-rank adaptation (Flower+Ray)  python main_ray.py
├── sparsyfed/   SparsyFed, sparsification (Flower+Hydra)   python -m project.main
├── data/        CIFAR-10/100 (downloaded, not in git)
├── PROVENANCE.md  source repository and commit of each folder
└── LICENSE
```

Each method folder has `scripts/run_paper.sh` (SLURM job with the paper
configuration) and `scripts/smoke_test.sh` (small CPU check).

| Method | Family | Folder | FedGTS / variant flags |
|---|---|---|---|
| FedAvg | Baseline (dense) | `fedavg/` | none |
| FedGTS | Sparsification + encoding | `fedavg/` | `--enable_sparse_masking --sparsity_rate 0.95 --sparsity_compression Automatic` |
| FedQClip | Quantization (8 bit) | `fedqclip/` | `--quantize true --bit 8` |
| FLoCoRA | Low-rank (LoRA, r = 32) | `flocora/` | `--strategy fedlora --lora_r 32 --lora_alpha 512` |
| SparsyFed | Sparsification | `sparsyfed/` | Hydra overrides, see `sparsyfed/scripts/run_paper.sh` |

## Shared configuration

All methods use CIFAR-10 or CIFAR-100, ResNet-18, 100 clients with a
Dirichlet (LDA) label split with α = 0.5, 10, 50 or 100 active clients per
round, 100 rounds, 5 local epochs, batch size 128 and learning rate 0.01.
The exact flags of each method are in its `scripts/run_paper.sh`.

The methods keep the conventions of their original implementations. Known
differences between them:

| Item | fedavg / FedGTS | fedqclip | flocora | sparsyfed |
|---|---|---|---|---|
| ResNet-18 stem | 3×3 conv, max-pool | 3×3 conv, max-pool | 3×3 conv, **no max-pool** | 3×3 conv, max-pool |
| Training augmentation | none | none | **RandomCrop + horizontal flip** | none |
| Client FLOP estimate | `--flops_count_method proxy` (FedAvg runs) or `profiler` (FedGTS runs) | own estimator in `FedQClip.py` | own estimator in `utils/` | own estimator in `project/` |

The FLOP estimators are part of each method's code and differ between methods.

## Environments

There is no single environment for all methods. Use one environment per
method, with the pinned versions below.

| Method | Python | PyTorch | Main packages | File |
|---|---|---|---|---|
| fedavg | 3.10 | 2.1.0 (CUDA 12.1) | torchvision 0.16.0 | [`fedavg/requirements.txt`](fedavg/requirements.txt) |
| fedqclip | 3.10 | 2.1.0 (CUDA 12.1) | torchvision 0.16.0 | [`fedqclip/requirements.txt`](fedqclip/requirements.txt) |
| flocora | 3.10 or 3.11 | 2.5.1 (CUDA 12.1) | Flower 1.12.0, Ray 2.10.0 | [`flocora/requirements.txt`](flocora/requirements.txt) |
| sparsyfed | 3.11 | 2.1.0 (CUDA 12.1) | Flower 1.5.0, Ray 2.6.3, Hydra 1.3.2 | [`sparsyfed/pyproject.toml`](sparsyfed/pyproject.toml) + [`poetry.lock`](sparsyfed/poetry.lock) |

Example with [uv](https://docs.astral.sh/uv/) (any virtual-environment tool works):

```bash
# fedavg (same for fedqclip and flocora, with their own folder and Python version)
cd fedavg
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

# sparsyfed
cd sparsyfed
poetry env use 3.11 && poetry install
```

The code was run on Linux. FLoCoRA and SparsyFed use Ray, which is not
supported well on native Windows; on Windows use WSL2.

## Data

Datasets are not stored in this repository. Download CIFAR-10 and CIFAR-100
once into `data/` at the repository root (about 700 MB including the downloaded archives), with any of the
environments above:

```bash
mkdir -p data
python -c "from torchvision import datasets as d; [f(root='data', train=t, download=True) for f in (d.CIFAR10, d.CIFAR100) for t in (True, False)]"
```

The launch scripts point every method to this folder (`--data_root` for
fedavg and fedqclip, `--dataset_path` for flocora, `dataset.dataset_dir` for
sparsyfed). Client partitions are created by each method at run time.

## Running

Small check on CPU (7 to 40 minutes per method on 2 CPU threads; it does not reproduce paper
numbers):

```bash
bash fedavg/scripts/smoke_test.sh
bash fedqclip/scripts/smoke_test.sh
bash flocora/scripts/smoke_test.sh
bash sparsyfed/scripts/smoke_test.sh
```

Paper configuration on a SLURM cluster: open the method's
`scripts/run_paper.sh`, choose the dataset, the number of active clients and
the variant by commenting and uncommenting the marked lines, then submit from
the repository root:

```bash
sbatch fedavg/scripts/run_paper.sh
```

W&B logging is off by default in the code. The paper scripts turn it on with
`--wandb_mode online` (or `wandb.setup.mode=online`); set `WANDB_ENTITY` or
pass `--entity` / `wandb.setup.entity` for your own account.

## Reproducibility

Reported values are the mean ± standard deviation over independent runs, each
with a client partition drawn from a Dirichlet distribution with α = 0.5.
[PROVENANCE.md](PROVENANCE.md) lists the source commit of every folder and the
commit recorded for each paper run.

## Cost accounting

- **Communication:** bytes of the serialized objects that each method sends,
  uplink and downlink, for the active clients of each round. No network
  protocol, encryption or framework framing overhead is added.
- **Computation:** code-level FLOP estimates for local training, evaluation,
  server aggregation, and compression/decompression. They are not hardware
  profiler measurements of time, energy or memory, and the estimator differs
  between methods (see the table above).

## Provenance and licenses

FLoCoRA, FedQClip and SparsyFed are adapted from their original
implementations; the original authors keep authorship of their methods and
code. FedAvg and FedGTS are our own PyTorch implementation.

| Folder | Original implementation | License |
|---|---|---|
| `fedavg/` | Own implementation | Apache-2.0 ([LICENSE](LICENSE)) |
| `fedqclip/` | [jianinghui/FedQClip](https://github.com/jianinghui/FedQClip) | MIT ([fedqclip/LICENSE](fedqclip/LICENSE)) |
| `flocora/` | [lgrativol/flocora_eusipco24](https://github.com/lgrativol/flocora_eusipco24) | Used with the authors' permission |
| `sparsyfed/` | [AGuastella/sparsyfed](https://github.com/AGuastella/sparsyfed) | Apache-2.0 ([sparsyfed/LICENSE](sparsyfed/LICENSE), changes in [sparsyfed/CHANGES.md](sparsyfed/CHANGES.md)) |

The root [LICENSE](LICENSE) (Apache-2.0) covers the material written for this
benchmark. Third-party code keeps its original license.

## Citation

Original method papers:

```bibtex
@inproceedings{McMahan2017CommunicationEfficient,
  title     = {Communication-Efficient Learning of Deep Networks from Decentralized Data},
  booktitle = {International Conference on Artificial Intelligence and Statistics (AISTATS)},
  author    = {McMahan, Brendan and Moore, Eider and Ramage, Daniel and Hampson, Seth and y Arcas, Blaise Aguera},
  year      = {2017},
  volume    = {54},
  pages     = {1273--1282},
  publisher = {PMLR}
}

@article{Qu2025FedQClip,
  title   = {FedQClip: Accelerating Federated Learning via Quantized Clipped SGD},
  author  = {Qu, Zhihao and Jia, Ninghui and Ye, Baoliu and Hu, Shihong and Guo, Song},
  year    = {2025},
  journal = {IEEE Transactions on Computers},
  volume  = {74},
  number  = {2},
  pages   = {717--730},
  doi     = {10.1109/TC.2024.3477972}
}

@inproceedings{Grativol2024FLoCoRA,
  title     = {FLoCoRA: Federated Learning Compression with Low-Rank Adaptation},
  booktitle = {European Signal Processing Conference (EUSIPCO)},
  author    = {Grativol, Lucas Ribeiro and Leonardon, Mathieu and Muller, Guillaume and Fresse, Virginie and Arzel, Matthieu},
  year      = {2024},
  address   = {Lyon, France},
  eprint    = {2406.14082},
  doi       = {10.48550/arXiv.2406.14082}
}

@inproceedings{Guastella2025SparsyFed,
  title     = {SparsyFed: Sparse Adaptive Federated Learning},
  booktitle = {International Conference on Representation Learning (ICLR)},
  author    = {Guastella, Adriano and Sani, Lorenzo and Iacob, Alex and Mora, Alessio and Bellavista, Paolo and Lane, Nic},
  year      = {2025},
  pages     = {14781--14813},
  address   = {Singapore}
}
```
