# Security and data hygiene

- **No credentials in the repository.** Hugging Face downloads used anonymous access. Environment variables are listed in `.env.example` with placeholder values only. `.env` is git-ignored.
- **Secret scan.** Run `bash scripts/secret_scan.sh` before every assessed release (Week 12 tag). It greps the tracked files for common key/token patterns. The latest result is in `logs/secret_scan.txt`.
- **Large / restricted files** (datasets, checkpoints) stay outside git under `$ATTNRES_DATA` and `/data/extra/weights/cisc8006`. They are referenced by path and checksum.
- **Agent data egress.** Only code, logs, aggregate metrics, course documents and the public paper were shared with the coding agent. No personal data of third parties, credentials or restricted data were shared. See `logs/agents/DATA_EGRESS.md`.
- **Personal data in the history.** Commit metadata contains team members' university/personal e-mail addresses (git author fields). The team accepted this for the public repository; e-mail addresses were removed from the documents (`CONTRIBUTIONS.md`). (Was: remove or rewrite them before making the repository public if required.
- **Destructive commands.** Training processes were stopped only through `scripts/watchdog.sh`, which matches our own process names. No `rm -rf` or overwrite of registered runs (see `experiments/README.md`).
