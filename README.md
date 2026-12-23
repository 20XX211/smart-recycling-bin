# Smart Recycling Bin

Place one item on the tray. When the infrared beam detects it, the Raspberry Pi captures an image and classifies it locally. A confident, stable prediction for plastic, metal, or glass opens the matching lid. The user deposits the item, and the lid closes automatically. Uncertain, unstable, or biodegradable predictions leave the lids closed.

[Project overview, wiring, and acceptance tests](PROJECT.md)

## Browser demo

From the project root, run `python3 -m recycling.web` and open `http://127.0.0.1:8080/`. The sorting simulation runs with the Python standard library. Photo classification requires the inference dependencies and model described below. Lid movements on this page are simulated.

### Take a photo on the Pi

Run the following commands on the Raspberry Pi after installing the dependencies below. Stop any running `live` process first so it releases the camera. Set `camera` in `config.local.json` to `pi` for a CSI camera or `usb` for a webcam connected to the Pi. Set `usb_index` to the webcam's device number if needed.

```sh
cd ~/smart-recycling-bin
git pull --ff-only
source .venv/bin/activate
python download_model.py
cp -n config.json config.local.json
python -m recycling.web --config config.local.json
```

If the web app is running on the Raspberry Pi, open a second terminal on Windows and forward the port over SSH. Replace the example username and hostname with the ones you use to log in.

```powershell
ssh -N -L 8081:127.0.0.1:8080 tanxi@ssw3308.local
```

Keep both terminals open and visit `http://127.0.0.1:8081/` in your Windows browser. Center a single item on a plain background. Click **Capture and classify** to take a picture with the Pi's camera. The server allows exposure to settle, captures one frame, releases the camera and returns a preview with the result. Snapshots stay in memory. Keep the web service on the default loopback address and use the SSH tunnel for remote access.

You can also select an existing photo and click **Classify photo**. Either source opens the matching simulated lid when the prediction meets both score thresholds. The lid closes after `open_seconds` (four seconds by default). The separate `live --actuate` mode requires the tray sensor and consecutive matching frames to move a physical servo.

## Terminal demo

Run these commands from the project root. The demo uses fixed predictions to exercise the three lids and the rejection logic.

```sh
python -m recycling demo
python -m unittest discover -s tests -v
```

## Classify a photo

Use 64-bit Python 3.11–3.13 with wheels available for your platform. Replace `bottle.jpg` with a clear photo of one item.

```sh
python -m pip install -r requirements-desktop.txt
python download_model.py
python -m recycling predict bottle.jpg
```

The command prints the predicted class, confidence, and the difference between the top two scores. The download script checks the model's SHA-256 checksum. Inference runs offline once the model is in place.

## Raspberry Pi setup

Use a Raspberry Pi 4 or 5 with 64-bit Raspberry Pi OS and a CSI or USB camera. For a CSI camera, use `rpicam-hello --list-cameras` to confirm that the Pi detects it. Wire the hardware and calibrate the lid positions as described in the project guide.

```sh
sudo apt update
sudo apt install -y python3-venv python3-picamera2 python3-opencv python3-gpiozero python3-lgpio python3-pil
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
cp config.json config.local.json
python -m recycling --config config.local.json live
```

The `live` command uses the camera and sensor and logs simulated lid movements. For a USB camera, set `camera` to `usb` and adjust `usb_index` for your device. Enable servo motion after calibrating the positions and completing the dry run.

```sh
python -m recycling --config config.local.json live --actuate
```

## Model provenance

The download script also verifies U²-NetP, a small foreground segmentation model. When the original confidence falls below the configured threshold, the classifier checks the subject crop and a mirrored view with a neutral background. Both views must agree and pass the existing thresholds. The dashboard reports the lower of their confidence scores. Tiny or clipped subjects skip this second pass. Installations with only the original classifier continue to use the full image. [U²-Net](https://github.com/xuebinqin/U-2-Net) · [ONNX weights from rembg](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx)

The project uses the MobileNetV3-Small ONNX weights published by Divyansh Shukla under the MIT license listed on the model card. The output order is metal, plastic, glass, and biodegradable. The four-class model can assign high scores to out-of-scope inputs such as paper, batteries, hands, or multiple items. Use pre-screened items for the classroom demo and measure incorrect opening rates under actual operating conditions. [Model card](https://huggingface.co/TheHelltaker/smart-waste-segregator) · [Reference preprocessing](https://github.com/divyanshuklai/smart-waste-segregator/blob/main/rpi-mobilenet/inference.py)
