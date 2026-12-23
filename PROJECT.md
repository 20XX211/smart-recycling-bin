# Smart Recycling Bin Project Guide

## Goal and scope

Build a three-compartment prototype for a classroom demonstration. The user places one item on a fixed tray. The Raspberry Pi classifies the material and opens the matching lid for the user to deposit the item. Independent lids let the team test the mechanical linkages and servo controls separately. Start with clean plastic bottles, metal cans, and intact glass containers. Follow local recycling rules when deciding what to accept.

## How it works

The dashboard and the `live --camera-trigger` command monitor the central 80% of the frame. Start with an empty tray and allow 1.5 seconds of stable video for calibration. When an object enters, the system allows at least 0.6 seconds for motion to settle and the lens to adjust. Continuous autofocus depends on camera support. The first stable decision ends the cycle until the tray clears. The sensor-based mode below remains available for installations with an infrared beam.

```mermaid
flowchart LR
    A[Beam detects an item on the tray] --> B[Camera captures a frame]
    B --> C[MobileNetV3 ONNX inference]
    C --> D{Three consecutive frames agree and pass the thresholds}
    D -->|Metal, plastic, or glass| E[Open the matching lid and close it after a delay]
    D -->|Timeout or item removed| F[Keep lids closed and log rejection]
    E --> G[Wait for the tray to stay clear]
    F --> G
    G --> A
```

By default, the classifier must score at least 0.85, with a gap of at least 0.20 between the top two scores. Three consecutive frames must meet both thresholds and agree on the material. A frame below either threshold or a change in label resets the count. At startup the system waits for an empty tray. Each interruption of the beam triggers one recognition attempt. The system becomes ready again after the tray stays clear for 0.5 seconds. The model and camera initialize before the servos, which initialize only in actuation mode. Inference processes each frame in memory, and the runtime logs lid actions and errors.

## Hardware and wiring

| Part | Quantity and purpose |
| --- | --- |
| Raspberry Pi 4 or 5, power supply, and microSD card | One set for classification and control |
| CSI camera or USB webcam | One, mounted directly above the tray |
| Infrared break-beam sensor with a 3.3 V-compatible open-drain output that goes low when interrupted | One set for detecting an item |
| Positional servos and lightweight lids | Three of each, one per compartment |
| Separate regulated servo supply | One, sized for the selected servos and expected load |
| Matte tray, lighting, mounts, and wiring | One set for consistent images and protected wiring |

| Connection | BCM GPIO | Physical header pin |
| --- | --- | --- |
| Sensor output, low when the beam is interrupted | 17 | 11 |
| Metal lid servo signal | 18 | 12 |
| Plastic lid servo signal | 23 | 16 |
| Glass lid servo signal | 24 | 18 |
| Common ground for the Pi, servo supply, and sensor | GND | 6 |

Check the sensor datasheet for its supply voltage and output polarity. Raspberry Pi GPIO inputs use 3.3 V logic. Use a suitable level shifter for a 5 V output. Power the servos from a separate supply rated for their load and confirm that they accept 3.3 V PWM and the default GPIO Zero servo pulse range. Disconnect power before wiring, and keep the servo supply's positive lead away from the Pi's GPIO pins. Confirm the pinout for your carrier board if you use a Compute Module. [Raspberry Pi GPIO guide](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-006553-WP-2-A%20history%20of%20GPIO%20usage%20on%20Raspberry%20Pi%20devices%2C%20and%20current%20best%20practices.pdf) · [GPIO Zero Servo API](https://gpiozero.readthedocs.io/en/stable/api_output.html#servo) · [Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf)

Disconnect the servo horns or mechanical linkages before checking travel and direction. Set the relative PWM positions `open` and `closed` for each lid so the servo stays within the mechanical limits. Actuation mode sends close commands to the lids in sequence at startup. Use lightweight lids, cover pinch points and servo arms, and keep a switch within reach to cut servo power. The sensor monitors the tray. Use the mechanical design to address pinching at the lid and behavior after power loss. Supervise classroom demonstrations.

## Acceptance tests and data collection

1. Run the automated tests and terminal demo. Expect one opening per supported material and rejections for the unclear and organic samples.
2. Connect the camera and sensor and run `live`. Start with a clear tray, confirm that a blocked beam triggers one attempt, and remove the item to confirm the system becomes ready again.
3. With fixed lighting and camera placement, test at least 20 distinct items per material, plus cardboard, an empty tray, and mixed items. Use intact glass containers. Record the actual material, prediction, lid opened if any, and elapsed time before opening.
4. Report correct openings divided by recyclable trials, incorrect openings divided by all trials, the rejection rate, and the median opening delay. Suggested classroom targets are at least 90% correct openings, at most 5% incorrect openings, and a median delay of at most three seconds. Fill in results after running the hardware tests.
5. Enable `--actuate` and check lid travel, closing, repeated deposits, and Ctrl+C. Normal shutdown attempts to close a moving lid. Test power loss and mechanical jams separately.

### Software verification

Five automated tests and the simulation ran on Windows. In a check using TrashNet photos numbered 1–5 for each of the three materials, 14 of 15 images passed the default thresholds with the correct class. One glass image was rejected at 0.822 confidence. This small static-image check leaves Raspberry Pi camera capture, frame consistency, wiring, and physical lid operation for the acceptance tests above. [TrashNet dataset](https://github.com/garythung/trashnet)

### Foreground detection check

The desktop comparison used all 1,393 glass, metal, and plastic images in the [resized TrashNet archive](https://github.com/garythung/trashnet/blob/master/data/dataset-resized.zip). Each image produced one routing decision with the default confidence and margin thresholds.

| Method | Correct lid | Incorrect lid | Kept closed |
| --- | ---: | ---: | ---: |
| Full image | 1,298 | 11 | 84 |
| Full image with foreground retry | 1,300 | 11 | 82 |

These images informed the retry rules, so the counts describe a development check. Measure performance on separate items captured with the installed Pi camera, including filled and empty bottles, transparent containers, and unsupported materials.

## Team responsibilities and next iteration

The vision team mounts the camera, prepares the background, collects local samples, and investigates misclassifications. The hardware team builds the compartments and mounts and calibrates the servos and sensor. The integration team handles deployment, measurements, and the classroom demo. If field errors are frequent, check lighting and framing, then collect images with the installed camera and train a model with an additional class for unsupported items. Split training, validation, and test data by physical item so nearby frames of the same item stay in one split.
