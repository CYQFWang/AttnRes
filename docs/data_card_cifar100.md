# Data card — CIFAR-100 (idea C scope tests)

| | |
|---|---|
| Source | HF `uoft-cs/cifar100` (fingerprints: train=047a0fee608abe9b, test=193be2aeaeb3c378) |
| Licence | CIFAR-100 (Krizhevsky, 2009); research use |
| Preparation | `python -m attnres_vit.data --out $ATTNRES_DATA/cifar100` (PIL -> RGB uint8 [N,32,32,3], fine labels) |
| Split | official train (50k) -> fixed 45k/5k train/val via `np.random.default_rng(0).permutation`, independent of the run seed; official test (10k) evaluated once per run |

| file | shape | SHA-256 |
|---|---|---|
| `train_x.npy` | [50000, 32, 32, 3] | `28a748078d4cc2dd7f2066dcab2f872201889eb5f4b57aa16a9741e849edf73c` |
| `train_y.npy` | [50000] | `233cdd4afc94cd00f3ddec6f8640168bf76a6872168cf6c5a9990ac9f144be3b` |
| `test_x.npy` | [10000, 32, 32, 3] | `07d73a0efc4b55099409d29f0fc41cabe10f3e931b970263d30ffaa27a053fa8` |
| `test_y.npy` | [10000] | `7827272d0fbeee517a81b235f35fae2128af64393371c2fdde1c8f9a638e4a1a` |
