"""Downloads the speaker-recognition model into speech/models/ (26.5 MB).

WeSpeaker ResNet34 trained on VoxCeleb2 (CC-BY-4.0):
https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM

Run it with the speech venv's Python:
    speech\\venv\\Scripts\\python.exe speech\\download_speaker_model.py
Then restart the speech service. Without this file voice recognition simply
stays off — speech-to-text and Noah's voice are unaffected.
"""

import hashlib
import os
import sys
import urllib.request

URL = "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx"
EXPECTED_BYTES = 26_530_309
DEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
DEST = os.path.join(DEST_DIR, "voxceleb_resnet34_LM.onnx")


def main() -> int:
    if os.path.exists(DEST) and os.path.getsize(DEST) == EXPECTED_BYTES:
        print(f"Already downloaded: {DEST}")
        return 0
    os.makedirs(DEST_DIR, exist_ok=True)
    partial = DEST + ".part"
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response, open(partial, "wb") as out:
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            digest.update(chunk)
            total += len(chunk)
            print(f"\r  {total / 1e6:.1f} MB", end="", flush=True)
    print()
    if total != EXPECTED_BYTES:
        os.remove(partial)
        print(f"Unexpected size ({total} bytes, expected {EXPECTED_BYTES}) — not kept.", file=sys.stderr)
        return 1
    os.replace(partial, DEST)
    print(f"Saved {DEST}\nsha256 {digest.hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
