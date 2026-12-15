"""Integrity and cache identity checks for the opt-in H3 cache."""
from pathlib import Path
import zipfile

import torch


def model_files(signature):
    """Include the files resolved by the upstream loaders, even after an in-place update."""
    import folder_paths

    def walk(node):
        if not isinstance(node, dict):
            return
        params = node.get("inputs", {})
        for key, value in params.items():
            if isinstance(value, dict):
                yield from walk(value)
            elif isinstance(value, str):
                if key == "vae_name":
                    group = "vae"
                elif key.startswith("clip_name"):
                    group = "text_encoders"
                elif key == "lora_name":
                    group = "loras"
                else:
                    continue
                name = folder_paths.get_full_path(group, value)
                if not name:
                    yield [group, value, "unresolved"]
                    continue
                p = Path(name).resolve()
                st = p.stat()
                yield [group, str(p), st.st_size, st.st_mtime_ns, st.st_ino]

    return list(walk(signature.get("upstream")))


def identity(signature, accum):
    return {"schema": 2, "input": signature, "files": model_files(signature), "fp16_accum": bool(accum)}


def read_validated(path, expected, version, media, lazy=False):
    # Test zip members before skipping the encoders. mmap avoids a second
    # full copy of the tensor payload when reading just the metadata.
    if lazy:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid H3 tensor checksum")
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=lazy)
    field = "media_key" if media else "cache_key"
    if not isinstance(data, dict) or data.get("version") != version or data.get(field) != expected:
        raise ValueError("Unexpected H3 cache identity")
    if media:
        z = data.get("latent")
        if not isinstance(z, torch.Tensor) or z.ndim not in (4, 5) or not z.numel():
            raise ValueError("Invalid reference VAE tensor")
    else:
        positive = data.get("positive")
        latent = data.get("latent")
        if (not isinstance(positive, list) or not positive or not isinstance(latent, dict)
                or "samples" not in latent or int(data.get("length", 0)) < 1
                or int(data.get("frames_cap", -1)) < 0):
            raise ValueError("Invalid H3 conditioning payload")
        tensors = latent["samples"].get("tensors", [])
        if (len(tensors) != 2 or not all(isinstance(t, torch.Tensor) and t.numel() for t in tensors)
                or tensors[0].ndim != 5 or tensors[1].ndim != 4):
            raise ValueError("Invalid H3 audio/video latent")
    return data


def valid(path, expected, version, media=False):
    if not path.is_file():
        return False
    try:
        read_validated(path, expected, version, media, lazy=True)
    except Exception:
        return False
    return True


def temp_root():
    """Resolve only at runtime, keeping machine paths out of saved widgets."""
    import tempfile
    try:
        import folder_paths
        root = folder_paths.get_temp_directory()
    except (ImportError, AttributeError, OSError, RuntimeError):
        root = None
    return Path(root or tempfile.gettempdir())


def cache_root(custom=""):
    return Path(custom).expanduser() if custom else temp_root() / "h3-cond-cache"
