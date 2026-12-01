# Communication-Efficient FL Benchmark

A benchmark that compares compression methods for federated learning under one shared configuration and one cost-accounting protocol.

## Language

### Code and history

**Method folder**:
One standalone project in this repository that implements one or more methods (for example `fedavg/` holds FedAvg and FedGTS).
_Avoid_: module, package, sub-repo

**Development repository**:
The separate repository where a method folder was developed and where its full change history lives.
_Avoid_: base repo, copy repo, upstream (when it means our own repository)

**Original implementation**:
The third-party repository published by the authors of a method, from which a development repository started.
_Avoid_: upstream (alone), source

**Paper-run commit**:
The commit of a development repository that was recorded for a run reported in the paper or the thesis.
_Avoid_: paper version, final version

### Experiments

**Variant**:
One configuration of a method that appears as its own row in the results (for example SparsyFed + CSR).
_Avoid_: mode, flavour

**Active clients**:
The clients that take part in one round (10, 50 or 100 of the 100 clients).
_Avoid_: participating clients, selected clients, "cl"

**Paper configuration**:
The full set of settings used for the reported runs of one method and variant.
_Avoid_: default config, standard config

**Smoke test**:
A short run on CPU that checks that a method starts, trains, aggregates and finishes; it does not reproduce reported numbers.
_Avoid_: quick test, sanity run

### Methods

**FedGTS**:
FedAvg with global quantile-threshold sparsification of the client update and automatic per-tensor choice of the encoding.
_Avoid_: GS, Gauss-Southwell (old project name)
