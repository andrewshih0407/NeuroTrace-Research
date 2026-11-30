"""
Frozen ImageNet/self-supervised backbones used as fixed feature extractors.

NOTHING HERE IS TRAINED. Each backbone maps an image to a pooled embedding
with weights that never change, so the embeddings are a deterministic function
of the image file alone. They are computed once for every
(task, backbone, preprocess) combination -- all five augmented views at once --
and cached to data/_embeddings/.

That caching is outside the cross-validation loop on purpose and it is not
leakage: no label, and no statistic pooled across images, enters the
computation. Everything that is *fitted* (scaler, PCA, classifier) lives
inside the training fold; see improve_cv.py.

BACKBONES

  effnetv2b0   Keras EfficientNetV2-B0, 1280-d   <- the current baseline
  resnet50v2   Keras ResNet50V2,        2048-d
  effnetv2s    torchvision EfficientNetV2-S, 1280-d
  convnext_t   torchvision ConvNeXt-Tiny,     768-d
  resnet50     torchvision ResNet-50 (V2 training recipe), 2048-d
  dinov2_vitb  timm ViT-B/14 DINOv2,          768-d
  clip_vitb    timm ViT-B/16 CLIP (OpenAI),   768-d

  The two Keras entries keep the existing baseline reproducible bit-for-bit
  inside the same harness, and let the search separate "a better backbone
  helped" from "better preprocessing helped".

  DINOv2 is trained at 518x518 and is run here at 224x224 with interpolated
  position embeddings. That is a deliberate compute compromise on a CPU-only
  machine and it may cost the model some accuracy; it is recorded in the
  report rather than hidden.
"""
import os

import numpy as np

from common.imageprep import PREPROCS, VIEWS, prepare_batch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(HERE, "data", "_embeddings")
IMG_SIZE = 224

# name -> (framework, dim). Populated lazily; dim is confirmed on first use.
BACKBONES = {
    "effnetv2b0": "keras",
    "resnet50v2": "keras",
    "effnetv2s": "torch",
    "convnext_t": "torch",
    "resnet50": "torch",
    "dinov2_vitb": "timm",
    "clip_vitb": "timm",
}

_MODELS = {}


# ------------------------------------------------------------------- keras ---

def _keras_model(name):
    from tensorflow.keras.applications import EfficientNetV2B0, ResNet50V2

    if name == "effnetv2b0":
        # weights="imagenet" + no explicit preprocessing is exactly what
        # evaluate_cv.py does: EfficientNetV2 in Keras rescales internally.
        m = EfficientNetV2B0(include_top=False, weights="imagenet",
                             input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg")
        return m, None
    if name == "resnet50v2":
        from tensorflow.keras.applications.resnet_v2 import preprocess_input

        m = ResNet50V2(include_top=False, weights="imagenet",
                       input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg")
        return m, preprocess_input
    raise KeyError(name)


def _keras_forward(name, arr_uint8, batch=32):
    model, prep = _MODELS[name]
    out = []
    for i in range(0, len(arr_uint8), batch):
        x = arr_uint8[i:i + batch].astype("float32")
        if prep is not None:
            x = prep(x)
        out.append(model.predict(x, verbose=0))
    return np.concatenate(out).astype("float32")


# ------------------------------------------------------------------- torch ---

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def torch_device():
    """CUDA when available, else CPU. Frozen weights, so the device changes
    only floating-point round-off, never what is computed."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _torch_model(name):
    import torch
    import torchvision.models as tvm

    torch.set_grad_enabled(False)
    if name == "effnetv2s":
        m = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        m.classifier = torch.nn.Identity()
        norm = (IMAGENET_MEAN, IMAGENET_STD)
    elif name == "convnext_t":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = torch.nn.Identity()
        norm = (IMAGENET_MEAN, IMAGENET_STD)
    elif name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Identity()
        norm = (IMAGENET_MEAN, IMAGENET_STD)
    elif name == "dinov2_vitb":
        import timm

        m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                              num_classes=0, img_size=IMG_SIZE)
        norm = (IMAGENET_MEAN, IMAGENET_STD)
    elif name == "clip_vitb":
        import timm

        m = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True,
                              num_classes=0)
        norm = (CLIP_MEAN, CLIP_STD)
    else:
        raise KeyError(name)
    m.eval()
    m.to(torch_device())
    return m, norm


def _torch_forward(name, arr_uint8, batch=16):
    import torch

    model, (mean, std) = _MODELS[name]
    dev = torch_device()
    mean_t = torch.tensor(mean).view(1, 3, 1, 1).to(dev)
    std_t = torch.tensor(std).view(1, 3, 1, 1).to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(arr_uint8), batch):
            x = torch.from_numpy(arr_uint8[i:i + batch]).permute(0, 3, 1, 2).float().to(dev) / 255.0
            x = (x - mean_t) / std_t
            out.append(model(x).cpu().numpy())
    return np.concatenate(out).astype("float32")


# ------------------------------------------------------------------ public ---

def _get(name):
    if name not in _MODELS:
        kind = BACKBONES[name]
        _MODELS[name] = _keras_model(name) if kind == "keras" else _torch_model(name)
    return _MODELS[name]


def _cache_path(task, backbone, preproc):
    return os.path.join(CACHE_DIR, f"{task}__{backbone}__{preproc}.npz")


def extract(task, paths, backbone, preproc, views=VIEWS, verbose=True):
    """Return an array of shape (n_views, n_images, dim), cached on disk.

    The cache key includes the exact path list, so adding or removing an image
    invalidates it rather than silently misaligning features with labels.
    """
    if backbone not in BACKBONES:
        raise KeyError(f"unknown backbone {backbone!r}")
    if preproc not in PREPROCS:
        raise KeyError(f"unknown preprocess {preproc!r}")

    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = _cache_path(task, backbone, preproc)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == list(paths) and list(z["views"]) == list(views):
            return z["X"]
        if verbose:
            print(f"      cache stale for {backbone}/{preproc}, recomputing")

    _get(backbone)
    fwd = _keras_forward if BACKBONES[backbone] == "keras" else _torch_forward
    mats = []
    for v in views:
        arr = prepare_batch(paths, preproc=preproc, view=v, size=IMG_SIZE)
        mats.append(fwd(backbone, arr))
        if verbose:
            print(f"      {backbone}/{preproc}/{v}: {mats[-1].shape}", flush=True)
    X = np.stack(mats)                                   # (views, n, dim)
    np.savez_compressed(cache, X=X, paths=np.array(paths), views=np.array(views))
    return X


def free(backbone=None):
    """Drop model weights from memory (7 backbones at once is wasteful)."""
    if backbone is None:
        _MODELS.clear()
    else:
        _MODELS.pop(backbone, None)
