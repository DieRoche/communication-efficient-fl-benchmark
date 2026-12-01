# Changes to SparsyFed

This folder is a modified copy of [AGuastella/sparsyfed](https://github.com/AGuastella/sparsyfed), commit `334bc74` (2025-04-16), licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

The modified code is the state used for the paper runs (DieRoche/sparsyfed_copy, commit `b212df9`). Main changes: communication (traffic) accounting, FLOP accounting, optional CSR transport compression of client updates, W&B reporting, and configuration for the benchmark. The full change history is in [DieRoche/sparsyfed_copy](https://github.com/DieRoche/sparsyfed_copy).

Files changed with respect to the original commit (scripts/, LICENSE and this file are new):

```text
added     plotting/plots/cifar_lda_partition_plot.py
added     project/fed/compression
added     project/fed/utils/traffic.py
added     project/task/cifar_resnet18/efficientnet.py
added     project/task/utils/sparsyfed_conv_smoke_test.py
added     project/utils/model_diagnostics.py
modified  .gitignore
modified  README.md
modified  project/client/client.py
modified  project/conf/cifar_resnet18.yaml
modified  project/conf/cub_vit.yaml
modified  project/conf/dataset/cifar_lda.yaml
modified  project/conf/fed/cifar_resnet18.yaml
modified  project/conf/fed/cub_vit.yaml
modified  project/conf/fed/speech_resnet18.yaml
modified  project/conf/speech_resnet18.yaml
modified  project/conf/strategy/fedavgFLASH.yaml
modified  project/conf/task/cifar_resnet18.yaml
modified  project/fed/server/strategy/fedavgDynamics.py
modified  project/fed/server/strategy/fedavgFLASH.py
modified  project/fed/server/strategy/fedavgHFLASH.py
modified  project/fed/server/strategy/fedavgHetero.py
modified  project/fed/server/strategy/fedavgNZ.py
modified  project/fed/server/wandb_history.py
modified  project/fed/server/wandb_server.py
modified  project/fed/utils/utils.py
modified  project/fed/utils/weight_dynamics_utils.py
modified  project/main.py
modified  project/task/cifar_resnet18/dataset_preparation.py
modified  project/task/cifar_resnet18/dispatch.py
modified  project/task/cifar_resnet18/models.py
modified  project/task/cifar_resnet18/train_test.py
modified  project/task/cub_vit/train_test.py
modified  project/task/default/dispatch.py
modified  project/task/default/train_test.py
modified  project/task/utils/sparsyfed_modules.py
modified  project/utils/utils.py
```
