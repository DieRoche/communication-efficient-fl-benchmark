# Pin each method folder to its paper-run commit

Each method folder holds the last paper-run commit of its development repository, not the tip of its branch. The tips contain later fixes to cost accounting (FedQClip FLOPs, FLoCoRA traffic phases, FedAvg serialized payload size), so the tip code would not produce the reported costs. Changes that can alter results (seeding of client partitions, accounting fixes, aligning the ResNet-18 of FLoCoRA) go in separate, later changes so that each one can be reviewed on its own. Where a run used an older commit than the folder, PROVENANCE.md lists it.
