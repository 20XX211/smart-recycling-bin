# Smart Recycling Bin

The Raspberry Pi detects an item entering a stationary camera view and classifies it locally. A confident, stable prediction for plastic, metal, or glass opens the matching lid. The user deposits the item, and the lid closes automatically. The camera trigger works without an infrared sensor.

[Project overview, wiring, and acceptance tests](PROJECT.md)

## Browser demo

From the project root, run `python3 -m recycling.web` and open `http://127.0.0.1:8080/`. The sorting simulation runs with the Python standard library. Photo classification requires the inference dependencies and model described below. Lid movements on this page are simulated.

### Automatic camera detection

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

Keep both terminals open and visit `http://127.0.0.1:8081/` in your Windows browser. Keep the web service on the default loopback address and use the SSH tunnel for remote access.

1. Fix the camera above an empty, evenly lit tray. Click **Start automatic detection** once. Wait for **Ready for an item**.
2. Place one object inside the dashed guide and move your hands away. The camera requests continuous autofocus on supported devices. Fixed-focus cameras need a suitable mounting distance.
3. The system waits for motion to settle, then checks three consecutive frames by default. A supported prediction must meet both score thresholds in every frame to open a simulated lid. The lid closes after `open_seconds` (four seconds by default). A recognized computer mouse gets an electronics recycling message and keeps the lids closed.
4. Remove the item. After the tray stays clear for half a second, place the next item. Use **Stop detection** to release the camera. Restart detection with an empty tray if you move the camera or change the lighting.

Frames stay in memory. The website simulates lid motion. To use the same camera trigger from a terminal, stop the browser stream and run `python -m recycling --config config.local.json live --camera-trigger`. After calibrating the servos, add `--actuate` for physical operation. Running `live` without `--camera-trigger` uses the infrared sensor.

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

The download script installs a quantized [CLIP ViT-B/16 image encoder](https://huggingface.co/Xenova/clip-vit-base-patch16) for computer mice and plastic drinkware. The bundled `drinkware_prompts.npz` contains the prompt text, group offsets and normalized text vectors computed with the matching quantized text encoder. The classifier compares the highest cosine similarity in each group and applies a softmax at scale 100. The displayed match score is relative to these prompt groups. It does not measure the probability that a material is recyclable. A confident mouse match blocks routing. A plastic drinkware match can resolve an uncertain material prediction but cannot override a confident glass or metal decision. Rerun `python download_model.py` after upgrading an older installation.

The download script also verifies U²-NetP, a small foreground segmentation model. When the original confidence falls below the configured threshold, the classifier checks the subject crop and a mirrored view with a neutral background. Both views must agree and pass the existing thresholds. The dashboard reports the lower of their confidence scores. Tiny or clipped subjects skip this second pass. Installations with only the original classifier continue to use the full image. [U²-Net](https://github.com/xuebinqin/U-2-Net) · [ONNX weights from rembg](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx)

The project uses the MobileNetV3-Small ONNX weights published by Divyansh Shukla under the MIT license listed on the model card. The output order is metal, plastic, glass, and biodegradable. The four-class model can assign high scores to out-of-scope inputs such as paper, batteries, hands, or multiple items. Use pre-screened items for the classroom demo and measure incorrect opening rates under actual operating conditions. [Model card](https://huggingface.co/TheHelltaker/smart-waste-segregator) · [Reference preprocessing](https://github.com/divyanshuklai/smart-waste-segregator/blob/main/rpi-mobilenet/inference.py)
