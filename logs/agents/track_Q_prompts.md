Some of key prompts: 

```text
the project study attention residual its variants: see the overview `attn_res.md`. The method focus on the relation between model's final output and layers' outputs. It claims more diverse and flexible architecture at this level could improve capability. Moreover, such modification can also change the numerical behavior of intermediates and gradients. the original paper `attnRes.pdf` pay additional discussion on deployment performance, which is not in scope of current study. 
the project use smaller model to conduct the study. the experiments target three parts: - reproduce the claims/main conclusions from original paper - do more comprehensive experiment to get more insight about this fascinating topic. - following this method, add our own modification to push this direction further. some variants are mentioned in "Component design" of 5.3 and Table 5.
the two run are in `runs/*` and existing metrics we gathered are gooding start point. focus on model architecture and pay less attention on other things.
```

```text
implement the training script `train.py`
- use part of data from DIR for test run, use `multipack_loader.py`.
- the model is implemented in `modeling_qwen3_attnres.py`. train with bf16,  cosine schedule over one epoch with 500 warm up steps,  peak lr=5e-4
- select suitable batch_size and max_len 
- use same tokenizer as HuggingFaceTB/SmolLM2-360M but with 32k context len. handle text data that longer than max_len properly. 
- remind me if i miss something i need to decide.
```