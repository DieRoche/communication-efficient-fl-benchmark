# One pinned environment per method

Each method folder has its own environment file instead of one shared environment. FLoCoRA (Flower 1.12, Ray 2.10, PyTorch 2.5.1) and SparsyFed (Flower 1.5, Ray 2.6.3, PyTorch 2.1.0) were run with incompatible versions, and changing them could change results. fedavg and fedqclip use the versions stated in the thesis (Python 3.10, PyTorch 2.1.0).
