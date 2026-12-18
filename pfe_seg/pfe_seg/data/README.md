# data/

One folder per dataset. Contents are git-ignored; only this file is tracked.

```
data/
  waw_tace/
    manifest.csv            standard manifest (built by notebooks/01_waw_tace_dataset.ipynb)
    ...                     CT, tumor masks, liver masks in NIfTI on the same voxel grid
  mct_ldiag/
    manifest.csv            standard manifest (built by notebooks/02_mct_ldiag_dataset.ipynb)
    ...
```

If the data already sits somewhere else (for example the persistent volume), link it instead of copying:

```
ln -s "/home/jovyan/data/mct_ldiag dataset" data/mct_ldiag
```

or point to it with an environment variable: `export PFE_DATA_MCT_LDIAG="/home/jovyan/data/mct_ldiag dataset"`.
The column definition of manifest.csv is in docs/OUTPUT_SCHEMA.md.
