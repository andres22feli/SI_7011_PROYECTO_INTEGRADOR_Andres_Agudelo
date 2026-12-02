import gc
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import bp.timesfm3_emb as t3  # noqa: E402
from bp.paths import N_SAMPLES  # noqa: E402
from bp.timesfm3_emb import MODOS, chequeo_rapido3, embed_batch3  # noqa: E402
from bp.timesfm_emb import POOLINGS, load_timesfm_embeddings  # noqa: E402


class _FakeTF3:
    """Imita TimesFM3Torch.decode: relleno a la izquierda hasta múltiplo de 32, parches del horizonte al final y, por
    cada (variable, parche), un estado [media del parche, media del parche sobre TODAS las variables, índice]. La
    segunda componente mezcla canales: distingue 'conjunto' de 'separado'. Los parches del horizonte valen 1000."""

    def __init__(self):
        self.llamadas = []

    def parameters(self):
        return iter([torch.zeros(3)])

    def decode(self, target, horizon=0, return_aux_outputs=False):
        assert horizon > 0
        b, v, t = target.shape
        self.llamadas.append(v)
        pad = (-t) % 32
        x = torch.nn.functional.pad(target, (pad, 0))
        p = x.reshape(b, v, -1, 32).mean(-1)                                       # (b, v, n_ctx)
        n_ctx = p.shape[-1]
        idx = torch.arange(n_ctx, dtype=torch.float32).expand(b, v, -1)
        h = torch.stack([p, p.mean(1, keepdim=True).expand(-1, v, -1), idx], -1)  # (b, v, n_ctx, 3)
        n_hor = max(-(-horizon // 32), 2)
        h = torch.cat([h, torch.full((b, v, n_hor, 3), 1000.0)], 2)
        return None, {"__call__:transformer_output": h}


def _x():
    return torch.stack([torch.full((N_SAMPLES,), 2.0), torch.full((N_SAMPLES,), -1.0)])[None].repeat(3, 1, 1)


def test_embed_batch3_shapes_channels_and_horizon_excluded():
    m = _FakeTF3()
    e = embed_batch3(m, _x(), "conjunto")
    assert e.shape == (3, 2, len(POOLINGS), 3) and e.dtype == torch.float32 and m.llamadas == [2]
    assert torch.allclose(e[0, 0, 1], torch.tensor([2.0, 0.5, 117.0]))         # last: parche 117, no el horizonte
    assert torch.allclose(e[0, 1, 1], torch.tensor([-1.0, 0.5, 117.0]))
    assert torch.allclose(e[0, 0, 0, 2], torch.tensor(58.5))                   # mean: 118 parches de contexto
    s = embed_batch3(m, _x(), "separado")
    assert m.llamadas == [2, 1]                                                # cada canal como serie aparte
    assert torch.allclose(s[0, 0, 1], torch.tensor([2.0, 2.0, 117.0]))         # sin mezcla entre canales
    assert torch.allclose(s[0, 1, 1], torch.tensor([-1.0, -1.0, 117.0]))
    with pytest.raises(AssertionError):
        embed_batch3(m, _x(), "otro")


def test_chequeo_rapido3_with_fake():
    r = chequeo_rapido3(_FakeTF3(), _x())
    assert all(r["pasa"].values()), r


def _fake_seq(root: Path, n: int = 5, fp: str = "abc") -> Path:
    root.mkdir(parents=True)
    X = np.zeros((n, 2, N_SAMPLES), np.float16)
    for i in range(n):
        X[i, 0], X[i, 1] = i, -i
    np.save(root / "train.npy", X)
    np.save(root / "val.npy", X[:3])
    for sp, k in (("train", n), ("val", 3)):
        np.savez(root / f"{sp}_index.npz", subject=np.array([f"p{i // 2}" for i in range(k)]), seg=np.arange(k))
        (root / f"{sp}.json").write_text(json.dumps({"fingerprint": fp}))
    return root


def test_build_timesfm3_loads_once_caches_per_mode_and_invalidates(tmp_path, monkeypatch):
    seq, out = _fake_seq(tmp_path / "seq"), tmp_path / "emb3"
    cargas = []
    monkeypatch.setattr(t3, "load_backbone3", lambda dev, rev: cargas.append(1) or _FakeTF3())
    kw = dict(seq_dir=seq, out_dir=out, batch=2, device="cpu", log_every=0)
    r = t3.build_timesfm3_embeddings(**kw)
    assert len(cargas) == 1 and all(r["chequeo"]["pasa"].values())
    assert all(i["built"] for i in r["info"].values()) and set(r["info"]) == {(m, s) for m in MODOS for s in ("train", "val")}
    for m, mezcla in (("conjunto", 0.0), ("separado", None)):
        e = load_timesfm_embeddings("train", out_dir=out / m, seq_dir=seq, pooling="last")
        assert e["E"].shape == (5, 6)
        filas = np.arange(5)
        assert np.allclose(e["E"][:, 0], filas) and np.allclose(e["E"][:, 3], -filas)   # PPG y luego ECG
        assert np.allclose(e["E"][:, 1], 0.0 if m == "conjunto" else filas)             # mezcla solo en conjunto
    del e
    gc.collect()
    r2 = t3.build_timesfm3_embeddings(**kw)                                   # todo en caché: no carga el modelo
    assert len(cargas) == 1 and r2["chequeo"] is None and not any(i["built"] for i in r2["info"].values())
    (seq / "val.json").write_text(json.dumps({"fingerprint": "otra"}))       # cambian las señales de val
    r3 = t3.build_timesfm3_embeddings(**kw)
    assert len(cargas) == 2 and {k for k, i in r3["info"].items() if i["built"]} == {(m, "val") for m in MODOS}


def _tf3_disponible() -> bool:
    try:
        import timesfm3.torch  # noqa: F401
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(t3.TF3_ID, "config.json", revision=t3.TF3_REVISION), str)
    except Exception:
        return False


@pytest.mark.skipif(not _tf3_disponible(), reason="sin el paquete timesfm3 o sin el checkpoint de TimesFM 3 en caché")
def test_real_timesfm3_checks(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    m = t3.load_backbone3("cpu")
    assert not any(p.requires_grad for p in m.parameters()) and not m.training
    tt = np.arange(N_SAMPLES) / 125
    x = torch.tensor(np.stack([np.stack([np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * 2 * f * tt)]) for f in (1.0, 1.5)]),
                     dtype=torch.float32)
    r = chequeo_rapido3(m, x)
    assert all(r["pasa"].values()), r
