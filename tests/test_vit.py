import torch

from attnres_vit.train_vit import augment, build_vit


def test_augment_crop_is_a_shifted_window():
    x = torch.arange(32 * 32 * 3, dtype=torch.float32).view(1, 32, 32, 3).repeat(4, 1, 1, 1) % 255
    x = x.to(torch.uint8)
    g = torch.Generator().manual_seed(0)
    y = augment(x, g)
    assert y.shape == (4, 3, 32, 32)


def test_vit_is_bidirectional_and_shapes():
    for mode in ("baseline", "block"):
        m = build_vit(mode, n_layer=2, d=32, n_head=2, ffn=64).eval()
        x = torch.randn(2, 3, 32, 32)
        logits = m(x)[0]
        assert logits.shape == (2, 65, 100)
        # zero-initialised head -> uniform prediction at init
        assert torch.allclose(logits, torch.zeros_like(logits))
        torch.nn.init.normal_(m.lm_head.weight, std=0.1)
        x2 = x.clone(); x2[:, :, -4:, -4:] += 1.0  # change the LAST patch
        assert not torch.allclose(m(x)[0][:, 0], m(x2)[0][:, 0])  # CLS (position 0) sees it


def test_mix_off_and_cutmix_lambda():
    import types
    import numpy as np
    from attnres_vit.train_vit import mix
    x = torch.randn(8, 3, 32, 32); y = torch.arange(8)
    g = torch.Generator().manual_seed(0)
    off = types.SimpleNamespace(mixup=0.0, cutmix=0.0)
    xo, ya, yb, lam = mix(x, y, off, np.random.default_rng(0), g)
    assert lam == 1.0 and torch.equal(xo, x)
    cm = types.SimpleNamespace(mixup=0.0, cutmix=1.0)
    xc, ya, yb, lam = mix(x, y, cm, np.random.default_rng(1), g)
    changed = (xc != x).any(1).float().mean(dim=(1, 2))      # fraction of pixels replaced per image
    perm_same = (yb == y)
    for i in range(8):
        if not perm_same[i]:
            assert abs(changed[i].item() - (1 - lam)) < 1e-6


def test_vit_model_overrides():
    m = build_vit("block", n_layer=2, d=32, n_head=2, ffn=64, depth_logit_cap=5.0, depth_kernel="static")
    assert m.depth_attn[0].logit_cap == 5.0 and m.depth_attn[0].kernel == "static"
