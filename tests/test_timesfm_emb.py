import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.paths import N_SAMPLES  # noqa: E402
from bp.timesfm_emb import (POOLINGS, TIMESFM_DIM, build_timesfm_embeddings, embed_batch,  # noqa: E402
                            load_timesfm_embeddings, pad_left)


class _FakeBackbone(torch.nn.Module):
    """Imita TimesFM: cada parche de 32 -> un estado oculto [media del parche, fracción de relleno, índice del parche]."""

    def forward(self, x, mask):
        p = x.reshape(len(x), -1, 32)
        m = mask.reshape(len(x), -1, 32).float()
        idx = torch.arange(p.shape[1], dtype=torch.float32).expand(len(x), -1)
        return SimpleNamespace(last_hidden_state=torch.stack([p.mean(-1), m.mean(-1), idx], -1))


def _fake_seq(root: Path, n: int = 5, fp: str = "abc") -> Path:
    """cache/seq_inputs mínimo: train.npy (n, 2, T) donde el valor de cada fila y canal es conocido, índice y meta."""
    root.mkdir(parents=True)
    X = np.zeros((n, 2, N_SAMPLES), np.float16)
    for i in range(n):
        X[i, 0], X[i, 1] = i, -i                                  # PPG = i, ECG = -i
    np.save(root / "train.npy", X)
    np.savez(root / "train_index.npz", subject=np.array([f"p{i // 2}" for i in range(n)]), seg=np.arange(n))
    (root / "train.json").write_text(json.dumps({"fingerprint": fp}))
    return root


def _fake_encoder(x):
    """(B, C, T) -> (B, C, 2, 3): 'mean' = media de la señal, 'last' = 10 × media; sirve para comprobar el orden."""
    mu = x.mean(-1, keepdim=True)
    return torch.stack([mu.expand(-1, -1, 3), 10 * mu.expand(-1, -1, 3)], 2)


def test_pad_left_and_mask():
    x = torch.arange(2 * 70, dtype=torch.float32).reshape(2, 70)
    xp, mask = pad_left(x, 32)
    assert xp.shape == (2, 96) and mask.shape == (2, 96)
    assert (xp[:, :26] == 0).all() and torch.equal(xp[:, 26:], x)             # ceros a la izquierda, señal intacta
    assert mask[:, :26].eq(1).all() and mask[:, 26:].eq(0).all()               # 1 = relleno
    assert pad_left(torch.zeros(1, N_SAMPLES))[0].shape[1] == 3776             # 118 parches de 32


def test_embed_batch_pooling_and_channel_order():
    x = torch.stack([torch.full((N_SAMPLES,), 2.0), torch.full((N_SAMPLES,), -1.0)])[None]   # (1, 2, T)
    e = embed_batch(_FakeBackbone(), x)
    assert e.shape == (1, 2, len(POOLINGS), 3) and e.dtype == torch.float32
    # 'last' = último parche: sin relleno, valor del canal, índice 117
    assert torch.allclose(e[0, 0, 1], torch.tensor([2.0, 0.0, 117.0]))
    assert torch.allclose(e[0, 1, 1], torch.tensor([-1.0, 0.0, 117.0]))
    # 'mean' = media de los 118 parches (el primero lleva 26 ceros de relleno)
    assert torch.allclose(e[0, 0, 0, 2], torch.tensor(58.5)) and e[0, 0, 0, 1] > 0


def test_build_cache_alignment_and_invalidation(tmp_path):
    seq = _fake_seq(tmp_path / "seq")
    out = tmp_path / "emb"
    kw = dict(seq_dir=seq, out_dir=out, encoder=_fake_encoder, encoder_id="falso", device="cpu", log_every=0)
    r1 = build_timesfm_embeddings("train", batch=2, **kw)                     # batch < n: varios bloques
    assert r1["built"] and r1["n"] == 5
    assert not build_timesfm_embeddings("train", **kw)["built"]               # misma huella -> caché
    mask = np.array([1, 0, 1, 1, 0], bool)
    for pooling, k in (("mean", 1), ("last", 10)):
        e = load_timesfm_embeddings("train", out_dir=out, seq_dir=seq, mask=mask, pooling=pooling)
        assert e["E"].shape == (3, 6) and e["E"].dtype == np.float32           # (n, 2 canales · D)
        filas = np.array([0, 2, 3])
        assert np.allclose(e["E"][:, :3], k * filas[:, None]) and np.allclose(e["E"][:, 3:], -k * filas[:, None])
        assert list(e["subject"]) == ["p0", "p1", "p1"] and list(e["seg"]) == [0, 2, 3]
    del e
    gc.collect()                                                               # Windows: cerrar el memmap
    assert build_timesfm_embeddings("train", **{**kw, "encoder_id": "otro"})["built"]       # otro modelo -> recalcula
    (seq / "train.json").write_text(json.dumps({"fingerprint": "otra"}))
    assert build_timesfm_embeddings("train", **{**kw, "encoder_id": "otro"})["built"]       # otras señales -> recalcula
    with pytest.raises(AssertionError):
        load_timesfm_embeddings("train", out_dir=out, seq_dir=seq, pooling="max")


def _timesfm_disponible() -> bool:
    try:
        import transformers  # noqa: F401
        from huggingface_hub import try_to_load_from_cache
        from bp.timesfm_emb import TIMESFM_ID, TIMESFM_REVISION
        return isinstance(try_to_load_from_cache(TIMESFM_ID, "config.json", revision=TIMESFM_REVISION), str)
    except Exception:
        return False


@pytest.mark.skipif(not _timesfm_disponible(), reason="sin transformers o sin el checkpoint de TimesFM en la caché local")
def test_real_timesfm_shape_and_batch_invariance(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from bp.timesfm_emb import load_backbone
    m = load_backbone("cpu")
    assert not any(p.requires_grad for p in m.parameters()) and not m.training
    t = np.arange(N_SAMPLES) / 125
    x = torch.tensor(np.stack([np.stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * 2 * f * t)]) for f in (1.0, 1.5)]),
                     dtype=torch.float32)                                       # (2, 2, T)
    e = embed_batch(m, x)
    assert e.shape == (2, 2, len(POOLINGS), TIMESFM_DIM) and torch.isfinite(e).all()
    assert torch.allclose(embed_batch(m, x[:1]), e[:1], atol=1e-3)            # fp32: no depende del tamaño de lote
