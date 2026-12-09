# data (not included in this repository)

**Stage-2 evaluation:** these files are in `alienx_final_package.zip` on Google Drive; see "Assembling the
package" in `../README.md` for where to put them.

`run.sh`, `smoke_test.sh` and the training scripts expect two files here:

| file | contents | size |
|---|---|---|
| `train.csv` | Stage-1 training labels of the Poisoned Chalice competition (49,040 files) | 331 MB |
| `validation.csv` | Stage-1 validation files | 39 MB |

They are the competition's own data, so they are not redistributed here. Get them from the organisers
(the Hugging Face dataset `Poisoned-Chalice/ICSE-2027-public` and the competition's Kaggle page,
https://www.kaggle.com/competitions/poisoned-chalice-icse27) and place them in this folder.
`../SHA256SUMS` has the checksums of both files.
