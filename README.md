# The Air Mouse — turning your hand into a mouse 🖱️

ENGR-126 · Vibe Coding with AI · VCU College of Engineering · Project 7

The Air Mouse watches **one hand** through your laptop webcam (MediaPipe hand tracking) and uses it to control your real mouse cursor. No special hardware needed. Everything runs locally, with no cloud services and no paid APIs.

## Gestures

| Gesture | What it does |
|---------|--------------|
| **Point** with your index finger | Moves the cursor |
| **Pinch** (thumb tip + index tip), then release | Left click |
| **Pinch twice quickly** | Real double-click (opens files and folders) |
| **Pinch and hold** (about half a second) | Drag (mouse button is held down until you open your fingers) |
| **Peace sign**, then move your hand up or down | Scroll |

A few details that make it feel good to use:

- Only a box in the middle of the camera image (the yellow **ACTIVE REGION**) is mapped to the whole screen, so small finger movements travel a long way.
- Cursor movement is smoothed, and it automatically becomes more responsive on fast sweeps.
- When a pinch starts, the cursor snaps back to where it was a split second earlier so the click lands on what you were aiming at.
- Pinch distance is measured relative to your hand size, so it works whether your hand is near or far.
- If your hand leaves the camera view, the Air Mouse stops acting. It never clicks without a hand in view.

## Requirements

- Python 3.9 – 3.12 (**3.11 recommended**)
- A webcam
- Windows is the primary target. macOS and Linux should work too, but are less tested.
- Python packages:
  - `mediapipe==0.10.21` (installs OpenCV and NumPy too)
  - `pyautogui`

> **Important:** this program uses MediaPipe's classic `mp.solutions.hands` API, which was removed in newer MediaPipe releases (0.10.31 and later). Stay on `mediapipe==0.10.21`.

## Setup

1. Put the script in its own folder. The code's error messages call it `air_mouse.py`, but any name works, such as `main.py`.
2. Install the packages (in PyCharm's Terminal or any terminal):

   ```
   python -m pip install mediapipe==0.10.21 pyautogui
   ```

   If you have a `requirements.txt` in the folder with those two lines, `python -m pip install -r requirements.txt` works too.

3. Run it:

   ```
   python main.py
   ```

A camera window titled **Air Mouse - ENGR-126 Project 7** opens and stays on top of other windows.

## How to quit

- Click the camera window and press **ESC** or **Q**.
- Or close the camera window with its **X** button.
- **Emergency stop:** shove the real mouse or trackpad cursor into the **top-left corner** of the screen. PyAutoGUI's fail-safe stops the program.

However the program ends, the left mouse button is released, the webcam is turned off, and the window closes.

## What the camera window shows

- **HAND:** detected or not detected
- **GESTURE / ACTION:** what the program thinks you are doing (clicks flash in orange)
- **CURSOR CONTROL:** active or paused
- **MOUSE BUTTON:** up, or held down while dragging
- **PINCH DIST:** the live pinch measurement, with the start and end thresholds
- **FPS, CONFIDENCE, STATE, REGION, SMOOTHING, SCROLL:** tuning info along the bottom

## Tuning it to feel right

All settings are at the top of the script under `SETTINGS`.

| Problem | Try changing |
|---------|--------------|
| Clicks don't register | Raise `PINCH_THRESHOLD`. Watch **PINCH DIST** while touching your fingers and set the start value a bit above it. |
| Pinch keeps releasing or flickering | Raise `PINCH_RELEASE_THRESHOLD` |
| Cursor is too jumpy | Lower `SMOOTHING_FACTOR`, or raise `CURSOR_DEADBAND_PIXELS` |
| Cursor lags behind your finger | Raise `SMOOTHING_FACTOR` or `SMOOTHING_FACTOR_FAST` |
| Too sensitive / hard to aim | Make the active region bigger (`ACTIVE_REGION_*`) |
| Have to move your hand too far | Make the active region smaller |
| Double-clicks are too hard | Raise `DOUBLE_CLICK_INTERVAL` (but single clicks get slower) |
| Drag starts too soon or too late | Change `DRAG_HOLD_TIME` |
| Scrolling too fast or slow | Change `SCROLL_SENSITIVITY` |
| Peace sign isn't recognized | Lower `FINGER_EXTENDED_RATIO` |
| Low FPS (below about 20) | Set `MODEL_COMPLEXITY = 0` |
| Wrong camera | Set `CAMERA_INDEX = 1` |
| Window too small for a classroom demo | Set `DISPLAY_SCALE` to 1.5 or 2.0 |

## Troubleshooting

- **"MediaPipe has no mp.solutions"**: run `python -m pip install mediapipe==0.10.21` (needs Python 3.9–3.12).
- **Webcam won't open**: close Zoom, Teams, and the Camera app, since only one program can use the camera at a time. On Windows, check *Settings → Privacy & security → Camera* and allow desktop apps. You can also try `CAMERA_INDEX = 1`.
- **Cursor won't move or click**: Windows blocks programs from controlling windows that run as administrator, and the lock and UAC screens. Try a normal window, or run PyCharm as administrator.
- **PyAutoGUI can't read the screen size**: run it on your normal desktop, not a locked screen or remote session.
- **Tracking gets bad when your hand is low**: keep your fingertip inside the yellow box so your wrist stays in the camera picture.

## Safety notes

- PyAutoGUI's fail-safe is on, so the top-left-corner emergency stop always works. The program keeps the cursor 2 pixels away from the screen edges so it can't trigger it by accident.
- The Air Mouse controls your **real** mouse. Keep your trackpad or mouse within reach the first time you try it.
