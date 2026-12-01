# Copy code from the development repositories instead of importing history

The method folders are plain copies of one commit, and PROVENANCE.md records the repository, branch and commit. We did not use `git subtree` to import the full history, because it would add hundreds of small automated commits to this repository, and the development repositories already keep that history. After this change, this repository is the only place where the benchmark code is developed.
