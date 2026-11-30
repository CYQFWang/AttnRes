# Licences and attribution

| component | origin | licence | notes |
|---|---|---|---|
| Track S code (`src/`, `scripts/`, `tests/`) | written by the team with coding-agent assistance (see `AI_USAGE.md`) | no open-source licence granted (authors' default copyright) | — |
| Track Q code (`src/attnres_qwen3/`, `scripts/qwen3_data_stats.py`) | written by Member B; `modeling_qwen3_attnres.py` extends and imports Hugging Face `transformers` Qwen3 modelling code | team code: as above; imported `transformers` code: **Apache-2.0** | keep the Apache-2.0 notice of `transformers` when redistributing derived code |
| Method | Kimi Team, *Attention Residuals*, arXiv:2603.15031; pseudocode from github.com/MoonshotAI/Attention-Residuals | per arXiv / repository terms | cited, re-implemented, not copied |
| PyTorch, transformers, datasets, tokenizers, numpy, matplotlib, numba, … | PyPI | BSD / Apache-2.0 / MIT (see `environment/requirements.lock.txt`) | unmodified dependencies |
| WikiText-103 | Merity et al. 2016, via HF | CC BY-SA 3.0 | not redistributed |
| FineWeb-Edu | HuggingFaceFW | ODC-By 1.0 (+ Common Crawl ToU) | not redistributed |
| CIFAR-100 | Krizhevsky 2009, via HF | CIFAR terms, research use | not redistributed |
| cosmopedia-v2 (smollm-corpus) | HuggingFaceTB | ODC-By 1.0 | not redistributed |
| GPT-2 tokenizer | OpenAI via HF | MIT | — |
| SmolLM2 tokenizer | HuggingFaceTB | Apache-2.0 | — |
| Coding agent | Claude Code (Anthropic) | — | contributions recorded in `AI_USAGE.md` and in commit trailers `Co-Authored-By` |
