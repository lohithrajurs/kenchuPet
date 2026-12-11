"""Optional private image retention. OFF by default: images are processed in memory and discarded."""
import os, secrets
import config


def save_private(user_id, jpeg_bytes):
    folder = os.path.join(config.UPLOAD_DIR, str(int(user_id)))
    os.makedirs(folder, exist_ok=True)
    name = secrets.token_hex(16) + ".jpg"          # never use a user-supplied filename
    with open(os.path.join(folder, name), "wb") as f:
        f.write(jpeg_bytes)
    return f"{int(user_id)}/{name}"


def delete(ref):
    if not ref:
        return
    base = os.path.realpath(config.UPLOAD_DIR)
    path = os.path.realpath(os.path.join(base, ref))
    if path.startswith(base + os.sep) and os.path.isfile(path):
        os.remove(path)
