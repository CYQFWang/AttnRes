# Data card — WikiText-103 (tokenised)

| | |
|---|---|
| Dataset | HF `Salesforce/wikitext`, config `wikitext-103-raw-v1` (fingerprints train/val/test: 7dabb830ac9ebb0d, ea37ea707fafbf9f, c30409b5a24d230f) |
| Licence | CC BY-SA 3.0 |
| Tokenizer | HF `openai-community/gpt2` (GPT-2 BPE, vocab 50257; model vocab padded to 50304) |
| Preparation | lines concatenated in file order, no special tokens, stored as uint16 (`python -m attnres.data prepare`) |
| Prepared | 2026-11-19, `/data/extra/datasets/wikitext103` on the dev server |

| split | tokens | words (whitespace) | eval windows (1024) | SHA-256 of `<split>.bin` |
|---|---|---|---|---|
| train | 117,920,140 | 101,425,671 | - | `d5ad8fbcec7265eb2024ac768aa7fceccedf8205f22aa490cbf6d8a383239755` |
| validation | 247,289 | 213,886 | 241 | `779d0535788af8d1a8c617fe868d8ded86cd8f69a7d604849e17e1936043ada8` |
| test | 283,287 | 241,211 | 276 | `e8497e99f24f302a3915759761ab5a448e2935a9f75a15f5a0d14c6838ea86aa` |

Training budget: 1,800 steps × 65,536 tokens = 117.96M tokens ≈ 1.00 epoch of the train split.
Verify with `python -m attnres.data verify --dir $ATTNRES_DATA/wikitext103`.
