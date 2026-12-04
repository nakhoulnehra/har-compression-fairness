# Machines

Three machines ran the experiments. Result files and logs name the machine in their file names (`machine` column /
`--machine-name`); this table maps those names to the hardware. Every machine used Python 3.11 and PyTorch 2.7.1
(CPU build on Aya's laptop, cu118 build on the two GPU machines). Run times per machine are in [time.md](time.md).

| Name in result files | Machine | CPU | RAM | GPU | OS | Used for |
|---|---|---|---|---|---|---|
| `nakhoul-3050`, `Ansel` (host name) | Acer Swift X SFX14-41G laptop | AMD Ryzen 7 5800U, 8 cores / 16 threads, 1.9 GHz base | 16 GB | NVIDIA GeForce RTX 3050 Ti Laptop, 4 GB (driver 591.59) | Windows 11 Home, 64-bit | neural model selection; noise floor folds 0, 1, 3; compression grid folds 0, 1, 3; OPEX validation and held-out test folds 0, 1; analyses and figures |
| `uni-2080`, `LenovoP330-01` (host name) | Lenovo ThinkStation P330 workstation (university) | Intel Core, family 6 model 158 (Coffee Lake); exact model not recorded | not recorded | NVIDIA GeForce RTX 2080, 8 GB | Windows | noise floor folds 2, 3, 4; compression grid folds 2, 3, 4; low-bit quantization folds 0-4; OPEX validation and held-out test folds 2, 3, 4 |
| `aya-laptop`, `Aya` | Lenovo ThinkPad E14 Gen 5 (21JLS20R00) laptop | Intel Core i7-1355U (13th gen), 10 cores (2 P + 8 E) / 12 threads, 1.7 GHz base | 16 GB | NVIDIA GeForce MX550, 2 GB (not used) | Windows 11 Home, 64-bit | data download check; XGBoost model selection; CPU latency and SHAP timing; model freeze; baseline gap; LCI reproduction |

Storage: both laptops have a 512 GB NVMe SSD; the raw data take 1.4 GB (disk needs in
[requirements.md](requirements.md)).

Fold 3 of the noise floor and of the compression grid ran on both GPU machines as a cross-machine check; every
analysis uses uni-2080's copy of fold 3.
