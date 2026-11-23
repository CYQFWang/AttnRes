# Data provenance, licences, preparation and checksums

No dataset is committed to this repository. Datasets are downloaded from the Hugging Face Hub
(`HF_HUB_DISABLE_XET=1` was needed behind our proxy) into `$ATTNRES_DATA` and verified by SHA-256.

## Track S

| dataset | source / version | licence | used for | preparation | checksums |
|---|---|---|---|---|---|
| WikiText-103 raw v1 | HF `Salesforce/wikitext`, config `wikitext-103-raw-v1` | CC BY-SA 3.0 | main reproduction, scaling, MLM | `python -m attnres.data prepare --out $ATTNRES_DATA/wikitext103`; GPT-2 BPE, lines concatenated in file order | `docs/data_card.md`; verify with `python -m attnres.data verify --dir ...` |
| FineWeb-Edu | HF `HuggingFaceFW/fineweb-edu`, file `sample/10BT/000_00000.parquet` | ODC-By 1.0 (+ Common Crawl terms) | corpus / token-budget check | `python -m attnres.data prepare --dataset fineweb --out $ATTNRES_DATA/fineweb_edu_600m`; EOS after each document; disjoint-document val/test/train | `docs/data_card_fineweb.md` (incl. parquet SHA-256) |
| CIFAR-100 | HF `uoft-cs/cifar100` | CIFAR terms (research use) | idea C / D scope tests (ViT) | `python -m attnres_vit.data --out $ATTNRES_DATA/cifar100`; fixed 45k/5k train/val split | `docs/data_card_cifar100.md` |
| GPT-2 tokenizer | HF `openai-community/gpt2` | MIT | Track S tokenisation | downloaded by `transformers` | revision as resolved on 2026-11-19 |
| synthetic stream | generated (`attnres.data.synthetic_tokens`) | — | smoke test / fixtures | deterministic seed | — |

## Track Q

| dataset | source / version | licence | used for | preparation | checksums |
|---|---|---|---|---|---|
| cosmopedia-v2 | HF `HuggingFaceTB/smollm-corpus`, subset `cosmopedia-v2` | ODC-By 1.0 | all Track Q runs | `qwen3_track/train.py` (`datasets` + `MultipackDataLoader`, EOS = 0 appended, 4000 held-out docs); token statistics `qwen3_track/stats.py` | **open item** for the track owner (`qwen3_track/TRACEABILITY.md`) |
| SmolLM2 tokenizer | HF `HuggingFaceTB/SmolLM2-360M` | Apache-2.0 | Track Q tokenisation | `train.py --tokenizer` | revision: open item |

## Data sent to external services

No dataset content was sent to any API. Coding-agent interactions involved code, logs, aggregate metrics and the public paper. See `logs/agents/DATA_EGRESS.md`.
