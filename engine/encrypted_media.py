"""Session-local encrypted storage for decoded ComfyUI media."""
import io
import secrets
import tempfile
import threading
from pathlib import Path

import torch


_clips = {}
_lock = threading.Lock()
_CHUNK_BYTES = 32 * 1024 * 1024


def _chunks(tensor, axis):
    length = tensor.size(axis)
    if length == 0:
        yield tensor
        return
    unit_bytes = max(1, tensor.numel() // length * tensor.element_size())
    yield from tensor.split(max(1, _CHUNK_BYTES // unit_bytes), dim=axis)


def _write_tensor(directory, cipher, token, name, tensor, axis):
    count = 0
    for count, part in enumerate(_chunks(tensor, axis), start=1):
        # A narrow view may share storage with the whole clip. Copy just this chunk.
        part = part.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        buffer = io.BytesIO()
        torch.save(part, buffer)
        label = f"{name}-{count}"
        nonce = secrets.token_bytes(12)
        payload = cipher.encrypt(nonce, buffer.getvalue(), f"{token}/{label}".encode())
        (Path(directory) / label).write_bytes(nonce + payload)
    return count


def _read_tensor(directory, cipher, token, name, count, axis):
    parts = []
    for index in range(1, count + 1):
        label = f"{name}-{index}"
        payload = (Path(directory) / label).read_bytes()
        data = cipher.decrypt(payload[:12], payload[12:], f"{token}/{label}".encode())
        parts.append(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
    return parts[0] if count == 1 else torch.cat(parts, dim=axis)


class SaveEncryptedMedia:
    CATEGORY = "MiniMaxH3/PrefixStream"
    FUNCTION = "save"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("media_id",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)},
                "optional": {"audio": ("AUDIO",)}}

    def save(self, images, audio=None):
        import folder_paths
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        token = secrets.token_hex(32)
        cipher = AESGCM(AESGCM.generate_key(bit_length=256))
        root = Path(folder_paths.get_temp_directory())
        root.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(prefix="prefixstream-enc-", dir=root)
        try:
            frames = _write_tensor(directory.name, cipher, token, "frames", images, 0)
            samples = 0
            rate = None
            if audio is not None:
                rate = int(audio["sample_rate"])
                samples = _write_tensor(directory.name, cipher, token, "audio", audio["waveform"], -1)
            with _lock:
                _clips[token] = (directory, cipher, frames, samples, rate)
        except BaseException:
            directory.cleanup()
            raise
        return (token,)


class LoadEncryptedMedia:
    CATEGORY = "MiniMaxH3/PrefixStream"
    FUNCTION = "load"
    RETURN_TYPES = ("IMAGE", "AUDIO")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"media_id": ("STRING", {"default": ""})}}

    def load(self, media_id):
        with _lock:
            entry = _clips.get(media_id)
        if entry is None:
            raise ValueError("Unknown encrypted media ID. Save the clip again in this ComfyUI session.")
        directory, cipher, frames, samples, rate = entry
        images = _read_tensor(directory.name, cipher, media_id, "frames", frames, 0)
        audio = None
        if samples:
            waveform = _read_tensor(directory.name, cipher, media_id, "audio", samples, -1)
            audio = {"waveform": waveform, "sample_rate": rate}
        return images, audio
