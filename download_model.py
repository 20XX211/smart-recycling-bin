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
FOREGROUND_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
FOREGROUND_SHA256 = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
OBJECT_URL = ("https://huggingface.co/Xenova/clip-vit-base-patch16/resolve/342fdf2f67aded64d138ff074745fb4a5d2bba5f/"
              "onnx/vision_model_quantized.onnx")
OBJECT_SHA256 = "44eece4fe5fe4e0359a88268a327adf758633a1aade3917690b952bef1501f96"


def download(url, checksum, destination):
    destination.parent.mkdir(exist_ok=True)
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == checksum:
        print(f"Verified {destination}")
        return
    temp = None
    try:
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as file:
            temp = Path(file.name)
            with urlopen(url, timeout=30) as response:
                while chunk := response.read(65536):
                    digest.update(chunk)
                    file.write(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(f"Model checksum mismatch for {destination}")
        os.replace(temp, destination)
        print(f"Downloaded and verified {destination}")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    download(URL, SHA256, Path("models/waste_classifier.onnx"))
    download(FOREGROUND_URL, FOREGROUND_SHA256, Path("models/u2netp.onnx"))
    download(OBJECT_URL, OBJECT_SHA256, Path("models/clip-b16.onnx"))
