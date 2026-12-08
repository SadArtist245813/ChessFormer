# Dataset storage

The complete original `dataset.parquet` is stored as seven binary parts in
`dataset.parquet.parts/` using Git LFS. Each part is at most 1 GiB because the
original file exceeds GitHub's per-file limits, including Git LFS limits.
No rows were removed or changed. `manifest.json` in that folder records the size
and SHA-256 checksum of each part and of the original file.

After cloning, download the LFS objects and reconstruct the original file:

```sh
git lfs pull
python data/dataset_storage.py join
```

Run those commands from the repository root. The script requires only Python's
standard library. It verifies checksums and refuses to overwrite a different
existing file. `prepare_data.py` can then read `data/dataset.parquet` as before.

The ready-to-train dataset is stored separately at
`vision_chess/positions.sqlite`, also with Git LFS. Keep it together with
`vision_chess/manifest.json`. Downloading those files is enough for training;
reconstructing the original Parquet file is only needed to prepare a new dataset.
