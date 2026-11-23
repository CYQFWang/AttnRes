# Environments

| file | what it is | verified by |
|---|---|---|
| `requirements.lock.txt` | `uv pip freeze` of a **clean** venv (Python 3.12.13; no system packages) created on 2026-11-23 from PyPI | Track S `scripts/smoke.sh` passes (CPU); Track Q `--test` passes except check 1's absolute tolerance on CPU fp32 (see `logs/qwen3_selftest.txt`) |
| `track_S_gpu_training_env.txt` | key package versions of the environment that ran all Track S GPU jobs (Python 3.12.15, torch 2.8.0+cu128, A100-80GB, NVIDIA driver with CUDA 12.4) | every `runs/*/meta.json` records Python/torch/GPU per run |
| Track Q training environment | not recorded in its repository (needs torch with `torch.nn.attention.varlen`, transformers 5.x, optionally flash-attn-4 on sm90/sm100) | open item, `qwen3_track/TRACEABILITY.md` |

Recreate the clean environment:
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r environment/requirements.lock.txt
```
Note: the PyPI `torch==2.12.1` wheel is built for CUDA 13.0 and needs a recent driver. On older drivers (our server: CUDA 12.4), CPU checks work. For GPU training, install the matching CUDA build, e.g.
`uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128` (the Track S training version).
