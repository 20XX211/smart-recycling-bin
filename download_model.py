"""Fetch and verify the reference weights without external Python packages."""
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = ("https://huggingface.co/TheHelltaker/smart-waste-segregator"
       "/resolve/03837de64ee5e4418859ddad5315a2ca869b902a/"
       "mobilenetv3-small/waste_classifier.onnx")
SHA256 = "1b573d6cf827fa538062f76cec62975167957e7c123c0cc034a8a87a63852307"
DESTINATION = Path("models/waste_classifier.onnx")


def main():
    DESTINATION.parent.mkdir(exist_ok=True)
    if DESTINATION.is_file() and hashlib.sha256(DESTINATION.read_bytes()).hexdigest() == SHA256:
        print(f"Verified {DESTINATION}")
        return
    temp = None
    try:
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=DESTINATION.parent, delete=False) as file:
            temp = Path(file.name)
            with urlopen(URL, timeout=30) as response:
                while chunk := response.read(65536):
                    digest.update(chunk)
                    file.write(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Model checksum mismatch")
        os.replace(temp, DESTINATION)
        print(f"Downloaded and verified {DESTINATION}")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
