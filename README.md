# AttnRes scaled-faithful reproduction (CISC8006)

Reproduces and stress-tests one claim of *Attention Residuals* (Kimi Team, arXiv:2603.15031):
AttnRes lowers validation loss and suppresses depth-wise hidden-state growth relative to a PreNorm
baseline. Protocol, claim, decision rules and known differences are in **[PROTOCOL.md](PROTOCOL.md)**.

## Layout
```
src/attnres/model.py     GPT with residual = baseline | full | block (AttnRes rebuilt from the paper)
src/attnres/data.py      WikiText-103 prepare/verify (HF + GPT-2 BPE), synthetic stream, samplers
src/attnres/metrics.py   val loss/ppl, depth-wise dynamics, per-layer grad norms, growth ratio
src/attnres/train.py     one run -> runs/<run_id>/ + a row in experiments/registry.csv
scripts/smoke.sh         one-command system check (CPU, ~1 min)
scripts/run_repro.sh     simple launcher for bench | lrsweep | repro (one job per GPU)
scripts/run_queue.py     GPU job queue for a jobs file, respects logs/deadline.txt
scripts/pipeline.py      session pipeline: LR selection -> repro/ablation/pilots -> pilot rule -> full test
scripts/watchdog.sh      hard wall-clock limit: stops the queue and SIGINTs all runs at the deadline
experiments/jobs/        the exact job lists that were run
experiments/code_snapshots/  tar.gz of src/attnres per code hash (code_sha column in the registry)
scripts/aggregate.py     tables, paired CIs, verdicts (PROTOCOL §6), figures
configs/base.yaml        frozen reproduction config; configs/smoke.yaml for the system check
experiments/             registry.csv (every run, incl. failed) + README on record keeping
tests/                   unit tests for the method and the evaluation code
src/attnres_vit/         idea C scope pilot: same trunk as a bidirectional ViT on CIFAR-100
scripts/stage5.py        session stage 5 (mini scaling + ViT), PROTOCOL §14
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.12
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 1. System check (one command)
```bash
bash scripts/smoke.sh        # unit tests + 60-step synthetic run of all 3 variants; prints SMOKE CHECK PASSED
```

## 2. Data
```bash
export ATTNRES_DATA=/path/to/data            # large files stay outside git
HF_HUB_DISABLE_XET=1 PYTHONPATH=src python -m attnres.data prepare --out $ATTNRES_DATA/wikitext103
PYTHONPATH=src python -m attnres.data verify --dir $ATTNRES_DATA/wikitext103   # checks SHA-256 vs meta.json
```
Expected checksums: [docs/data_card.md](docs/data_card.md).

## 3. Runs (GPU host)
```bash
GPUS="0 1 2" bash scripts/run_repro.sh bench              # throughput, 30 steps/variant
GPUS="0 1 2" bash scripts/run_repro.sh lrsweep            # baseline-only LR sweep, seed 100
GPUS="0 1 2" LR=<chosen> bash scripts/run_repro.sh repro  # 3 variants x seeds {0,1,2}
python scripts/aggregate.py --group repro-v1 --out results/repro-v1
```
A single run: `PYTHONPATH=src python -m attnres.train --config configs/base.yaml --set model.residual=block train.seed=0`.

### Session of 2026-11-19 (8×A100, 7 h)
```bash
nohup setsid bash scripts/watchdog.sh 7 > logs/watchdog.log 2>&1 &
python scripts/run_queue.py --jobs experiments/jobs/lrsweep.txt --gpus 0,1,2,3,4,5,6,7 --est-min 25 &
nohup setsid python scripts/pipeline.py <lines-to-skip> > logs/pipeline.log 2>&1 &
```
Decisions taken by the pipeline: `logs/selected_lr.json`, `logs/selected_pilot.json`.

## Record keeping
See [experiments/README.md](experiments/README.md), [AI_USAGE.md](AI_USAGE.md), [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
