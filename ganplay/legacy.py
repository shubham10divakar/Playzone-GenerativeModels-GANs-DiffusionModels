"""Read NVIDIA-style network pickles *without* NVIDIA's source code.

StyleGAN2-ADA / StyleGAN3 / StyleGAN-XL / Projected-GAN / R3GAN all save
networks with `torch_utils.persistence`, which embeds the module source in the
pickle. Normally you need their `dnnlib` + `torch_utils` packages on the path to
unpickle. Here a custom Unpickler swaps those classes for inert stubs, so we can
pull out, for every network:

    class_name    e.g. 'training.networks.Generator'
    init_kwargs   constructor arguments (resolution, channels, ...)
    state_dict    all parameters + persistent buffers (dotted names)
    module_src    the original Python source of the network module

and then load the weights into a native `ganplay` model.

Safety: the unpickler is an allowlist. Only tensor/numpy/container rebuild
functions resolve to real objects; every other global becomes an inert stub, and
embedded source code is never executed. Still, prefer checkpoints from sources
you trust.
"""
from __future__ import annotations

import io
import pickle
from collections import OrderedDict
from dataclasses import dataclass, field

import torch


class _Stub:
    """Stands in for any foreign class; just remembers its pickled state."""

    _class_path = "?"

    def __init__(self, *args, **kwargs):
        self.__dict__["_args"] = args
        self.__dict__["_kwargs"] = kwargs

    def __setstate__(self, state):
        self.__dict__["_state"] = state

    def __setitem__(self, k, v):  # some dict-like classes (EasyDict) are rebuilt by item assignment
        self.__dict__.setdefault("_items", {})[k] = v


class _EasyDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


class _Persistent:
    """Result of `torch_utils.persistence._reconstruct_persistent_obj(meta)`."""

    def __init__(self, meta):
        self.meta = meta


def _reconstruct_persistent_obj(meta):
    return _Persistent(meta)


def _safe_load_from_bytes(b):
    return torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)


_SAFE_GLOBALS = {
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("copyreg", "_reconstructor"), ("_codecs", "encode"),
    ("torch._utils", "_rebuild_tensor"), ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"), ("torch._utils", "_rebuild_parameter_with_state"),
    ("torch", "Size"), ("torch.nn.parameter", "Parameter"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
}
_SAFE_BUILTINS = {"set", "frozenset", "slice", "range", "complex", "bytearray", "bytes", "dict", "list", "tuple",
                  "int", "float", "str", "bool", "object"}


class _Unpickler(pickle.Unpickler):
    """Allowlist unpickler: real objects only for tensor/numpy/container rebuilding, stubs for the rest."""

    def find_class(self, module, name):
        if module == "torch_utils.persistence" and name == "_reconstruct_persistent_obj":
            return _reconstruct_persistent_obj
        if name == "EasyDict":
            return _EasyDict
        if module == "torch.storage" and name == "_load_from_bytes":
            return _safe_load_from_bytes
        if module == "builtins" and name in _SAFE_BUILTINS:
            return super().find_class(module, name)
        if (module, name) in _SAFE_GLOBALS:
            return super().find_class(module, name)
        if module == "torch" and (name.endswith("Storage") or isinstance(getattr(torch, name, None), torch.dtype)):
            return getattr(torch, name)
        if module.startswith("numpy") and name.startswith("dtype"):  # numpy 2 dtype classes, e.g. Float32DType
            return super().find_class(module, name)
        # Anything else (network classes, torch.nn modules, ...) becomes an inert stub.
        return type(name, (_Stub,), {"_class_path": f"{module}.{name}"})


@dataclass
class NetInfo:
    class_name: str
    init_args: tuple
    init_kwargs: dict
    state_dict: "OrderedDict[str, torch.Tensor]"
    module_src: str | None = None
    attrs: dict = field(default_factory=dict)


def _state_of(obj):
    if isinstance(obj, _Persistent):
        return obj.meta.get("state") or {}
    if isinstance(obj, _Stub):
        st = obj.__dict__.get("_state")
        return st if isinstance(st, dict) else {}
    return {}


def _to_plain(x):
    """Recursively turn EasyDicts/stubs into plain python containers."""
    if isinstance(x, dict):
        return {k: _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_plain(v) for v in x)
    return x


def _collect(obj, prefix, sd):
    st = _state_of(obj)
    non_persistent = st.get("_non_persistent_buffers_set", set()) or set()
    for name, p in (st.get("_parameters") or {}).items():
        if p is not None:
            sd[prefix + name] = p.detach().clone()
    for name, b in (st.get("_buffers") or {}).items():
        if b is not None and name not in non_persistent:
            sd[prefix + name] = b.detach().clone()
    for name, child in (st.get("_modules") or {}).items():
        if child is not None:
            _collect(child, prefix + name + ".", sd)


def _net_info(obj) -> NetInfo:
    st = _state_of(obj)
    sd: OrderedDict[str, torch.Tensor] = OrderedDict()
    _collect(obj, "", sd)
    if isinstance(obj, _Persistent):
        class_name = obj.meta.get("class_name", "?")
        module_src = obj.meta.get("module_src")
    else:
        class_name = getattr(obj, "_class_path", "?")
        module_src = None
    attrs = {k: v for k, v in st.items()
             if not k.startswith("_") and isinstance(v, (int, float, str, bool, list, tuple))}
    return NetInfo(class_name=class_name,
                   init_args=tuple(_to_plain(st.get("_init_args", ()))),
                   init_kwargs=_to_plain(dict(st.get("_init_kwargs", {}) or {})),
                   state_dict=sd, module_src=module_src, attrs=attrs)


def read_pickle(path_or_bytes) -> dict:
    """Return {'G': NetInfo, 'D': NetInfo, 'G_ema': NetInfo, ...} for every network in the pickle."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        f = io.BytesIO(path_or_bytes)
        data = _Unpickler(f).load()
    else:
        with open(path_or_bytes, "rb") as f:
            data = _Unpickler(f).load()
    if not isinstance(data, dict):
        raise ValueError("Unsupported pickle: expected a dict of networks")
    out = {}
    for key, val in data.items():
        if isinstance(val, (_Persistent, _Stub)):
            out[key] = _net_info(val)
        else:
            out[key] = _to_plain(val)
    return out


def detect_family(class_name: str, state_dict=None, init_kwargs=None, module_src=None) -> str:
    """Guess the GAN family from class name, weight names, kwargs and (if present) embedded source."""
    c = class_name.lower()
    keys = list(state_dict or {})
    src = module_src or ""
    if "NoiseDimension" in (init_kwargs or {}) or any(k.endswith("AggregationLayer.Layer.weight") for k in keys) \
            or any(k.endswith("ExtractionLayer.Layer.weight") for k in keys):
        return "r3gan"
    if "networks_stylegan3" in c or "class SynthesisInput" in src or any(k.startswith("synthesis.input.") for k in keys):
        return "stylegan3"
    if "stylegan_xl" in c or "networks_stylegan3_resetting" in c:
        return "stylegan-xl"
    if "networks_fastgan" in c or "pg_modules" in c:
        return "projected-gan"
    if c.startswith("training.networks.") or "networks_stylegan2" in c or "def modulated_conv2d" in src             or any(k.startswith("synthesis.b4.const") for k in keys):
        return "stylegan2"
    return "unknown"
