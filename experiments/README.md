# Experiment record

- `registry.csv` gets **one row per invocation** of `attnres.train`, written in a `finally` block, so
  failed (`failed`) and Ctrl-C'd (`interrupted`) runs are recorded too. A run killed with SIGKILL has
  no row, but its `runs/<run_id>/meta.json` still says `"status": "running"`; add a row by hand with
  status `killed`.
- Each row links to: `commit` (+ `dirty` flag), `config_sha` (hash of the resolved config, which is also
  saved as `runs/<run_id>/config.yaml`), `seed`, `runtime_s`, `gpu_hours`, `device` and `out_dir`.
- **Never delete or overwrite rows or run folders.** A rerun gets a new `run_id`; `aggregate.py` uses
  the latest ok run per (variant, seed) and lists every duplicate and every failed run in its summary.
- Real runs must be launched from a **clean** working tree (`dirty=False`), so the commit fully
  describes the code.
- Groups: `bench` (throughput), `lrsweep-v1`, `repro-v1`, later `pilot-*` and `improve-*`.
- Negative or failed experiments get a short entry in `negative_results.md` (what, why it failed, run_ids).
