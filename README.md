# Sign Language Detection Using CNN

**Recognize American Sign Language (ASL) hand signs live from a webcam.**

Hold your hand inside the green box. The app finds your hand by its skin colour, turns it into a black-and-white silhouette, and a small CNN predicts the sign. It has three modes: ASL letters, ASL digits 0–10, and a calculator you operate with hand signs.

| L | V | W |
|---|---|---|
| ![Recognizing L](docs/demo_L.png) | ![Recognizing V](docs/demo_V.png) | ![Recognizing W](docs/demo_W.png) |

Each frame shows the hand with the background removed (top left), the binary mask the model sees (bottom left), and the live feed with the prediction (right).

## How it works

1. **Capture.** Each webcam frame is mirrored, and the area inside the box is cropped out.
2. **Skin detection.** Skin pixels are picked out by colour (YCrCb and HSV thresholds), which gives a binary mask of the hand.
3. **Classify.** The mask is resized to 80×80 and passed to the CNN, which predicts the sign shown on screen.
4. **Calculator mode** only accepts a symbol once it has been predicted in most of the recent frames, then evaluates the expression when you sign `=`.

## The model

![Model architecture](docs/architecture.png)

A small CNN in Keras: three convolution + max-pooling blocks, then a 512-unit dense layer and a softmax output. All three modes use the same network and differ only in the number of output classes:

| Mode | Flag | Model file | Classes |
|---|---|---|---|
| ASL alphabet | `-a` | `alphabetA-Z.h5` | 23 letters (all except R, S, X) |
| ASL digits | `-d` | `digit_model_0_10.h5` | 11 (0–10) |
| Calculator | `-c` | `digit_0_10_OP.h5` | 17 (digits, `+ - * /`, `=`, delete) |

The models were trained on binary hand images at 80×80 (see `training.py`), using SGD and light augmentation (small rotations, zoom, horizontal flip).

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install tensorflow tf_keras opencv-python pillow py_expression_eval

.venv/bin/python manage.py 0 -a      # python manage.py [camera index] [-a | -d | -c]
```

Press `q` in the video window to quit.

On a Mac, `0` can be an iPhone (Continuity Camera). If it is, use `1` for the built-in camera. The first run asks for camera permission for your terminal.

## Tips

- Use even light and a plain background that is not skin-coloured.
- Check the **Binary Skin** window: your hand should be white and the background black.
- The box size and position, mirroring and skin thresholds are set at the top of `gesture_recognition.py`.
