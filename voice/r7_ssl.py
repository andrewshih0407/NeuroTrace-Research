"""Round 7 V-D: frozen wav2vec2-base / WavLM-base-plus window embeddings (see r7_common.py docstring).

Windows are rebuilt with r7_features.windows (same trimming), resampled to 16 kHz, passed through each
model's published feature extractor, and hidden states of layers 6 and 12 are mean-pooled over time.
One .npz per (model, recording) in checkpoints/round7/features/ssl/. GPU when available. Resumable.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r7_common import FEATURE_DIR, SR_SSL, SSL_LAYERS, SSL_MODELS  # noqa: E402
from r7_features import all_paths, rec_key, windows  # noqa: E402

SSL_DIR = FEATURE_DIR / "ssl"
SSL_DIR.mkdir(parents=True, exist_ok=True)
BATCH = 32


def embed_model(short: str, hub_id: str, paths: list[str]) -> None:
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = AutoFeatureExtractor.from_pretrained(hub_id)
    model = AutoModel.from_pretrained(hub_id).to(dev).eval()
    print(f"{short}: {hub_id} on {dev}, do_normalize={getattr(fe, 'do_normalize', None)}", flush=True)
    todo = [p for p in paths if not (SSL_DIR / f"{short}_{rec_key(p)}.npz").exists()]
    for k, p in enumerate(todo):
        wins, sr = windows(p)
        wins16 = [librosa.resample(w, orig_sr=sr, target_sr=SR_SSL) if sr != SR_SSL else w for w in wins]
        out = {name: [] for name in SSL_LAYERS}
        for s in range(0, len(wins16), BATCH):
            inp = fe(wins16[s:s + BATCH], sampling_rate=SR_SSL, return_tensors="pt", padding=True)
            with torch.no_grad():
                hs = model(inp["input_values"].to(dev), output_hidden_states=True).hidden_states
            for name, layer in SSL_LAYERS.items():
                out[name].append(hs[layer].mean(dim=1).float().cpu().numpy())
        dim = model.config.hidden_size
        arrs = {name: (np.concatenate(v) if v else np.zeros((0, dim), np.float32)) for name, v in out.items()}
        dst = SSL_DIR / f"{short}_{rec_key(p)}.npz"
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrs, n=len(wins16), path=p)
        tmp.replace(dst)
        if (k + 1) % 25 == 0 or k + 1 == len(todo):
            print(f"  {short}: {k + 1}/{len(todo)} recordings", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ps = all_paths()
    for short, hub in SSL_MODELS.items():
        embed_model(short, hub, ps)
    print("V-D embeddings done", flush=True)
