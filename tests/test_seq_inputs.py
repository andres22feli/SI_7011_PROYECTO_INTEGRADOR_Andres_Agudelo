import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bp.paths import FS, N_SAMPLES  # noqa: E402
from bp.seq_inputs import build_seq_inputs, load_seq_inputs, prepare_segments  # noqa: E402

t = np.arange(N_SAMPLES) / FS


def _fake_splits(root: Path, n: int = 6, fp: str = "abc") -> Path:
    """cache/splits mínimo: una partición 'train' con PPG (pulso 1.2 Hz + deriva) y ECG (picos), y su manifest."""
    rng = np.random.default_rng(0)
    d = root / "train"
    d.mkdir(parents=True)
    ppg = np.stack([(5 + i) * np.sin(2 * np.pi * 1.2 * t) + 100 + 3 * t / 30 for i in range(n)]).astype(np.float32)
    ecg = np.stack([np.where((t * 1.2) % 1 < 0.02, 1.0, 0.0) + 0.01 * rng.normal(size=N_SAMPLES)
                    for _ in range(n)]).astype(np.float32)
    np.save(d / "ppg.npy", ppg)
    np.save(d / "ecg.npy", ecg)
    np.save(d / "labels.npy", np.tile([120.0, 70.0], (n, 1)).astype(np.float32))
    np.savez(d / "index.npz", subject=np.array([f"p{i // 3}" for i in range(n)]), seg=np.arange(n) % 3)
    (root / "manifest.json").write_text(json.dumps({"fingerprint": fp}))
    return root


def test_prepare_segments_filters_and_zscores():
    ppg = (7 * np.sin(2 * np.pi * 1.2 * t) + 100 + 0.5 * t)[None]        # pulso + offset + deriva lenta
    ecg = np.sin(2 * np.pi * 10 * t)[None] * 3 + 50
    x = prepare_segments(ppg, ecg)
    assert x.shape == (1, 2, N_SAMPLES) and x.dtype == np.float32
    assert np.allclose(x.mean(-1), 0, atol=1e-4) and np.allclose(x.std(-1), 1, atol=1e-3)   # z-score por canal
    # el filtro quita el offset y la deriva: queda el pulso de 1.2 Hz (amplitud absoluta borrada)
    assert np.corrcoef(x[0, 0, 500:-500], np.sin(2 * np.pi * 1.2 * t)[500:-500])[0, 1] > 0.99
    flat = prepare_segments(np.ones((1, N_SAMPLES)), np.ones((1, N_SAMPLES)))
    assert np.isfinite(flat).all() and np.abs(flat).max() < 1e-3                         # plano -> 0, no NaN


def test_build_cache_alignment_and_invalidation(tmp_path):
    splits = _fake_splits(tmp_path / "splits")
    out = tmp_path / "seq"
    r1 = build_seq_inputs("train", splits_dir=splits, out_dir=out, chunk=4)        # chunk < n: varios bloques
    assert r1["built"] and r1["n"] == 6
    r2 = build_seq_inputs("train", splits_dir=splits, out_dir=out)
    assert not r2["built"]                                                        # misma huella -> caché
    mask = np.array([1, 0, 1, 1, 0, 1], bool)
    s = load_seq_inputs("train", out_dir=out, mask=mask)
    assert s["X"].shape == (4, 2, N_SAMPLES) and s["X"].dtype == np.float32
    assert list(s["subject"]) == ["p0", "p0", "p1", "p1"] and list(s["seg"]) == [0, 2, 0, 2]
    # cada fila guardada es la del segmento crudo correspondiente (float16 ≈ float32)
    ref = prepare_segments(np.load(splits / "train" / "ppg.npy")[mask], np.load(splits / "train" / "ecg.npy")[mask])
    assert np.abs(s["X"] - ref).max() < 1e-2
    del s
    gc.collect()                                                                   # Windows: cerrar el memmap
    (splits / "manifest.json").write_text(json.dumps({"fingerprint": "otra"}))
    assert build_seq_inputs("train", splits_dir=splits, out_dir=out)["built"]     # cambió cache/splits -> recalcula
