# Provenance

Each method folder is a copy of one commit of a development repository. The
development repositories keep the full change history; this repository keeps
only the state used for the paper runs.

## Code in each folder

| Folder | Development repository | Branch | Commit | Original implementation | License |
|---|---|---|---|---|---|
| [`fedavg/`](fedavg/) | [DieRoche/fedavg_copy](https://github.com/DieRoche/fedavg_copy) | `gs-rule` | `8c35ad0` | Own implementation of FedAvg (McMahan et al., 2017) and FedGTS | [Apache-2.0](LICENSE) |
| [`fedqclip/`](fedqclip/) | [DieRoche/fedqclip_copy](https://github.com/DieRoche/fedqclip_copy) | `main` | `cc3aeea` | [jianinghui/FedQClip](https://github.com/jianinghui/FedQClip) (`0971fe2`) | [MIT](fedqclip/LICENSE) |
| [`flocora/`](flocora/) | [DieRoche/flocora_copy2](https://github.com/DieRoche/flocora_copy2) | `master` | `0fae7e3` | [lgrativol/flocora_eusipco24](https://github.com/lgrativol/flocora_eusipco24) (`13cd53f`), used with the authors' permission | Original has no license file |
| [`sparsyfed/`](sparsyfed/) | [DieRoche/sparsyfed_copy](https://github.com/DieRoche/sparsyfed_copy) | `virgin` | `b212df9` | [AGuastella/sparsyfed](https://github.com/AGuastella/sparsyfed) (`334bc74`) | [Apache-2.0](sparsyfed/LICENSE), changes in [CHANGES.md](sparsyfed/CHANGES.md) |

Changes made in this repository on top of those commits do not touch
training, aggregation or cost accounting:

- W&B is off (or offline) by default; the launch scripts turn it on.
- fedavg and fedqclip default to 100 clients with fraction 0.1, and accept
  `--data_root`.
- Personal settings (W&B entity, environment name, local paths) are removed.
- Environment files, launch scripts and smoke tests are added.
- sparsyfed asks Ray for a GPU only when CUDA is available, and a failed
  W&B cleanup command at the end of a run no longer fails the run.

## Commit of each paper run

The paper runs were launched from the development repositories. The table
lists the commit recorded for each method and variant. Where it differs from
the folder commit above, check out that commit in the development repository
to run the exact code.

| Method / variant | Run commit(s) | In this repository |
|---|---|---|
| FedAvg | `3965c9e` (fedavg_copy, `gs-rule`) | `fedavg/` at `8c35ad0` (later commit of the same branch) |
| FedGTS (automatic encoding, 95 % sparsity) | `8c35ad0` (fedavg_copy, `gs-rule`) | `fedavg/`, same commit |
| FedQClip (8 bit) | `cc3aeea` (fedqclip_copy) | `fedqclip/`, same commit |
| FLoCoRA (LoRA r = 32) | `1214426`, `6328a46`, `d5c4b9e`, `933911c`, `fed4596`, `0fae7e3` (flocora_copy2) | `flocora/` at `0fae7e3` (last of these) |
| SparsyFed | `b25639d` (not published); nearest published commit `c91293f` | `sparsyfed/` at `b212df9` |
| SparsyFed + CSR | `82e1dd7`, `e6abb30` (not published); nearest published commit `e536159` | `sparsyfed/` at `b212df9` |
| SparsyFed prune, no encoding | `2b4f3ab` (not published); nearest published commit `b212df9` | `sparsyfed/`, same commit |

The unpublished SparsyFed commits only existed on the compute cluster. They
are expected to match the nearest published commit plus changes to the
launch scripts.
