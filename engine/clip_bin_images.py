"""Authenticated storage for Clip Bin PNG assets, including legacy PNG reads."""
import io
import os
import tempfile
from pathlib import Path

from cryptography.fernet import Fernet
from PIL import Image


_session_cipher = Fernet(Fernet.generate_key())


def save_image(image, path, encrypt):
    if not encrypt:
        image.save(path, "PNG")
        return
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    encrypted = _session_cipher.encrypt(buffer.getvalue())
    with tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(encrypted)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def image_bytes(path):
    data = Path(path).read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data
    return _session_cipher.decrypt(data)


def open_image(path):
    return Image.open(io.BytesIO(image_bytes(path)))
