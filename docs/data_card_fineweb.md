# Data card — FineWeb-Edu 600M (corpus-robustness check, PROTOCOL §17 W2c)

| | |
|---|---|
| Source | HF dataset `HuggingFaceFW/fineweb-edu`, file `sample/10BT/000_00000.parquet` (SHA-256 `b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871`) |
| Licence | ODC-By 1.0 (FineWeb-Edu); subject to Common Crawl terms of use |
| Tokenizer | `openai-community/gpt2`, `<|endoftext|>` (50256) appended after every document |
| Split | documents in file order: validation = first docs until ≥2.5M tokens, test = next docs until ≥2.5M tokens, train = following docs, truncated at 600M tokens. Splits share no document. |
| Command | `HF_HUB_DISABLE_XET=1 python -m attnres.data prepare --dataset fineweb --out $ATTNRES_DATA/fineweb_edu_600m` |

| split | tokens | documents | SHA-256 |
|---|---|---|---|
| validation | 2,500,093 | 2,347 | `c174929792e27eedea95b9191ac2ced1e20bb47e1618d1af3e4367788f2170ce` |
| test | 2,500,322 | 2,445 | `7a4797a5b5144390ca2f430eb0b715b4616abebf50c801830a20c247e7c743e7` |
| train | 600,000,000 | 579,501 | `142bffa29bf3542dc3bcb88dfe30040f06122442ebbba4d5975dcdf3a7e89b17` |
