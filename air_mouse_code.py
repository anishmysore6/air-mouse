"""
==============================================================================
ENGR-126 - Vibe Coding with AI - VCU College of Engineering
PROJECT 7 - THE AIR MOUSE (turning your hand into a mouse)
==============================================================================

What this program does
----------------------
It watches ONE hand through the laptop webcam (MediaPipe hand tracking) and
turns it into a mouse:

    Point with the index finger ....... move the cursor
    Pinch (thumb tip + index tip) ..... left click
    Pinch twice quickly ............... real double-click (opens files/folders)
    Pinch and hold .................... drag (mouse button held down)
    Peace sign, move hand up/down ..... scroll

How to quit
-----------
    * Click the "Air Mouse" camera window, then press ESC or Q.
    * Or close the camera window with its X button.
    * EMERGENCY STOP: shove the real mouse/trackpad cursor into the TOP-LEFT
      corner of the screen. PyAutoGUI's fail-safe stops the program.

No matter how the program ends, the left mouse button is released.

Everything runs locally. No cloud services, no paid APIs.
"""

# ============================================================================
# 1. SETTINGS - change these numbers to tune how the Air Mouse feels
# ============================================================================

# ---- Camera ----------------------------------------------------------------
CAMERA_INDEX = 0            # 0 = built-in webcam. Try 1 if you have a second camera.
CAMERA_WIDTH = 640          # Small frames = fast tracking. 640x480 is plenty.
CAMERA_HEIGHT = 480

# ---- MediaPipe hand tracking -----------------------------------------------
HAND_DETECTION_CONFIDENCE = 0.6   # 0.0-1.0. Higher = fewer false hands, harder to detect.
HAND_TRACKING_CONFIDENCE = 0.6    # 0.0-1.0. Higher = steadier, but loses the hand sooner.
MODEL_COMPLEXITY = 1              # 1 = more accurate. 0 = faster (use if FPS is below ~20).

# ---- Active region (the "steering wheel" box) ------------------------------
# Only this box inside the camera image is mapped to the WHOLE screen, so a
# small finger movement moves the cursor a long way. Values are fractions of
# the camera image (0.0 = left/top edge, 1.0 = right/bottom edge).
#   Smaller box  -> more sensitive (less hand movement needed, harder to aim)
#   Bigger box   -> less sensitive (more hand movement needed, easier to aim)
# The box sits a little high on purpose: when your fingertip is near the
# bottom of the picture, your wrist leaves the picture and tracking gets worse.
ACTIVE_REGION_LEFT = 0.25
ACTIVE_REGION_RIGHT = 0.75
ACTIVE_REGION_TOP = 0.15
ACTIVE_REGION_BOTTOM = 0.65

# ---- Cursor smoothing ------------------------------------------------------
# We use an exponential moving average:
#       smoothed = alpha * new_position + (1 - alpha) * previous_smoothed
# alpha close to 0.0 -> very smooth, but the cursor lags behind your finger
# alpha close to 1.0 -> very responsive, but the cursor shakes
#
# To get BOTH steadiness and speed, alpha changes with how far the cursor has
# to travel: a still hand uses SMOOTHING_FACTOR (steady), a fast sweep uses
# SMOOTHING_FACTOR_FAST (quick). Set both to the same number if you want a
# plain fixed-alpha filter.
SMOOTHING_FACTOR = 0.20         # alpha for slow / precise movement
SMOOTHING_FACTOR_FAST = 0.60    # alpha for fast movement
FAST_MOVE_PIXELS = 200          # a jump this big (screen pixels) counts as "fast"
CURSOR_DEADBAND_PIXELS = 2      # ignore movements smaller than this (kills tiny shakes)

# ---- Pinch (thumb tip + index tip) -----------------------------------------
# Pinch distance is measured as a fraction of your hand size, so it works
# whether your hand is near or far from the camera. Watch the "PINCH DIST"
# number on screen: use a START value a bit above what you see when your
# fingers touch, and an END value clearly below what you see when pointing.
PINCH_THRESHOLD = 0.28          # distance BELOW this STARTS a pinch
PINCH_RELEASE_THRESHOLD = 0.40  # distance ABOVE this ENDS a pinch (hysteresis)

# Your fingertip moves a little as you close a pinch, which would drag the
# cursor off the thing you are aiming at. So when a pinch starts we put the
# cursor back where it was this many seconds ago, and hold it still.
CLICK_AIM_LOOKBACK = 0.15

# ---- Click / double-click / drag timing (seconds) --------------------------
DOUBLE_CLICK_INTERVAL = 0.40    # after a pinch, how long we wait for a 2nd pinch.
                                # Longer = easier double-clicks, slower single clicks.
DRAG_HOLD_TIME = 0.50           # hold a pinch this long to start dragging

# ---- Peace-sign scrolling --------------------------------------------------
SCROLL_SENSITIVITY = 20         # wheel notches if the hand moved the full camera height
SCROLL_DEADZONE = 0.02          # ignore hand movement smaller than this (fraction of
                                # camera height) so a still hand does not scroll
PEACE_CONFIRM_FRAMES = 3        # peace sign must be seen this many frames in a row
FINGER_EXTENDED_RATIO = 1.15    # how "straight" a finger must be to count as extended.
                                # Lower = easier to count as extended.

# ---- Safety ----------------------------------------------------------------
HAND_LOST_GRACE_TIME = 0.30     # seconds the hand may vanish before we give up on it
                                # (and release the mouse button if dragging).
                                # Use 0 to release the instant the hand is not seen.
SCREEN_EDGE_MARGIN = 2          # keep the cursor this many pixels away from screen
                                # edges so the Air Mouse never triggers the
                                # top-left-corner emergency stop by itself.

# ---- Display ---------------------------------------------------------------
WINDOW_NAME = "Air Mouse - ENGR-126 Project 7"
WINDOW_ALWAYS_ON_TOP = True     # keep the camera window visible during the demo
DISPLAY_SCALE = 1.0             # 1.5 or 2.0 makes the window bigger for a classroom
ACTION_FLASH_TIME = 0.8         # seconds a one-shot action (CLICK!) stays on screen


# ============================================================================
# 2. IMPORTS - with friendly messages if a package is missing
# ============================================================================
import sys
import time
import math
import atexit
from collections import deque

try:
    import cv2
except ImportError:
    sys.exit("ERROR: OpenCV is not installed.\n"
             "Fix:   python -m pip install -r requirements.txt")

try:
    import numpy as np
except ImportError:
    sys.exit("ERROR: NumPy is not installed.\n"
             "Fix:   python -m pip install -r requirements.txt")

try:
    import mediapipe as mp
except ImportError:
    sys.exit("ERROR: MediaPipe is not installed.\n"
             "Fix:   python -m pip install -r requirements.txt\n"
             "Note:  MediaPipe 0.10.21 needs Python 3.9 - 3.12 (3.11 recommended).")

# Newer MediaPipe releases (0.10.31 and later) removed the classic
# "mp.solutions.hands" API this program uses. Catch that early and explain it.
if not hasattr(mp, "solutions"):
    sys.exit("ERROR: This MediaPipe version has no 'mp.solutions' hand tracker.\n"
             "Fix:   python -m pip install mediapipe==0.10.21\n"
             "       (requires Python 3.9 - 3.12; Python 3.11 recommended)")

try:
    import pyautogui
except ImportError:
    sys.exit("ERROR: PyAutoGUI is not installed.\n"
             "Fix:   python -m pip install -r requirements.txt")

# PyAutoGUI normally sleeps 0.1 s after every call. That would make the
# cursor laggy, so we turn the pause off.
pyautogui.PAUSE = 0

# Keep the fail-safe ON: pushing the REAL mouse into the top-left corner
# raises an exception, which we catch to shut down cleanly.
pyautogui.FAILSAFE = True

# On Windows, PyAutoGUI's scroll() counts in raw wheel units where 120 units
# = one notch of a mouse wheel. On macOS/Linux 1 unit = one notch.
WHEEL_UNITS_PER_NOTCH = 120 if sys.platform == "win32" else 1


# ============================================================================
# 3. MEDIAPIPE LANDMARK NUMBERS (MediaPipe gives 21 points per hand)
# ============================================================================
WRIST = 0
THUMB_TIP = 4
INDEX_KNUCKLE, INDEX_MIDDLE_JOINT, INDEX_TIP = 5, 6, 8
MIDDLE_KNUCKLE, MIDDLE_MIDDLE_JOINT, MIDDLE_TIP = 9, 10, 12
RING_MIDDLE_JOINT, RING_TIP = 14, 16
PINKY_MIDDLE_JOINT, PINKY_TIP = 18, 20

# ============================================================================
# 4. STATE NAMES - the Air Mouse is always in exactly ONE of these states
# ============================================================================
STATE_NO_HAND = "NO HAND"                 # no hand visible -> do nothing at all
STATE_POINTING = "POINTING"               # index finger moves the cursor
STATE_PINCH_PENDING = "PINCH PENDING"     # pinch just started: click or drag? not sure yet
STATE_WAIT_SECOND_PINCH = "WAIT 2ND PINCH"  # short pinch ended: is a 2nd one coming?
STATE_DOUBLE_PINCH_HOLD = "DOUBLE PINCH"  # double-click sent, waiting for fingers to open
STATE_DRAGGING = "DRAGGING"               # mouse button is held DOWN
STATE_SCROLLING = "PEACE SCROLLING"       # peace sign: hand height scrolls the page


class AirMouseState:
    """One simple container for everything the program has to remember
    between camera frames. (No methods - it is just a labelled box of
    variables, which is tidier than a pile of global variables.)"""

    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height

        self.state = STATE_NO_HAND
        self.gesture_text = "NONE"         # shown on screen
        self.action_text = "WAITING FOR HAND"

        # One-shot actions (CLICK!) are "flashed" for a moment so the
        # audience can actually read them.
        self.flash_text = ""
        self.flash_until = 0.0

        # Cursor
        self.smooth_x = 0.0                # smoothed cursor position
        self.smooth_y = 0.0
        self.sent_x = None                 # last position actually sent to the OS
        self.sent_y = None
        self.cursor_history = deque()      # recent (time, x, y) for click aim
        self.drag_offset_x = 0.0           # keeps the cursor from jumping when a drag starts
        self.drag_offset_y = 0.0

        # Pinch
        self.is_pinching = False
        self.pinch_distance = 0.0
        self.pinch_start_time = 0.0
        self.pinch_release_time = 0.0

        # Peace sign
        self.peace_frames = 0              # frames in a row WITH a peace sign
        self.no_peace_frames = 0           # frames in a row WITHOUT one
        self.peace_confirmed = False
        self.scroll_anchor_y = 0.0
        self.scroll_remainder = 0.0        # fractions of a notch not scrolled yet

        # Safety
        self.mouse_button_is_down = False
        self.last_hand_time = 0.0
        self.confidence = 0.0


# ============================================================================
# 5. CAMERA + HAND TRACKER SETUP
# ============================================================================
def initialize_camera():
    """Open the webcam. Returns the camera object, or None if it failed."""
    if sys.platform == "win32":
        # DirectShow opens much faster than the default backend on Windows.
        camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(CAMERA_INDEX)   # fall back to the default
    else:
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        camera.release()
        return None

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    return camera


def create_hand_tracker():
    """Create the MediaPipe hand tracker, limited to ONE hand."""
    return mp.solutions.hands.Hands(
        static_image_mode=False,          # video mode: track between frames
        max_num_hands=1,                  # one-hand control only
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=HAND_DETECTION_CONFIDENCE,
        min_tracking_confidence=HAND_TRACKING_CONFIDENCE,
    )


def detect_hand(hand_tracker, frame):
    """Run MediaPipe on one (already mirrored) camera frame.

    Returns None if no hand is visible, otherwise a dictionary with:
        "points"     - list of 21 (x, y) landmark positions in camera PIXELS
        "raw"        - MediaPipe's own landmark object (used for drawing)
        "confidence" - MediaPipe's score for this hand (0.0 - 1.0)
    """
    frame_height, frame_width = frame.shape[:2]

    # OpenCV uses BGR colours, MediaPipe expects RGB.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hand_tracker.process(rgb_frame)

    if not results.multi_hand_landmarks:
        return None

    raw_landmarks = results.multi_hand_landmarks[0]

    # MediaPipe gives positions as fractions (0.0 - 1.0). Converting them to
    # pixels makes distances correct even though the image is not square.
    points = [(landmark.x * frame_width, landmark.y * frame_height)
              for landmark in raw_landmarks.landmark]

    # The classic API reports one score per hand (its confidence in the
    # left/right-hand classification). It is the closest thing to a live
    # tracking-confidence value, so that is what we display.
    confidence = 0.0
    if results.multi_handedness:
        confidence = results.multi_handedness[0].classification[0].score

    return {"points": points, "raw": raw_landmarks, "confidence": confidence}


# ============================================================================
# 6. GESTURE GEOMETRY
# ============================================================================
def calculate_distance(point_a, point_b):
    """Straight-line distance between two (x, y) points."""
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def get_hand_size(points):
    """A ruler that grows and shrinks with the hand: wrist to middle knuckle.
    Dividing other distances by this makes them independent of how close
    the hand is to the camera."""
    return max(calculate_distance(points[WRIST], points[MIDDLE_KNUCKLE]), 1.0)


def get_pinch_distance(points):
    """Thumb-tip to index-tip distance, as a fraction of hand size.
    Roughly: 0.1 - 0.2 = touching, 0.6 or more = clearly apart."""
    tip_gap = calculate_distance(points[THUMB_TIP], points[INDEX_TIP])
    return tip_gap / get_hand_size(points)


def detect_pinch(pinch_distance, was_pinching):
    """Decide whether the hand is pinching, using HYSTERESIS (two thresholds).

    Starting a pinch needs the fingers closer than PINCH_THRESHOLD, but once
    pinching, they must open past the larger PINCH_RELEASE_THRESHOLD to stop.
    The gap between the two numbers stops the pinch flickering on/off when
    the distance hovers right at the edge.
    """
    if was_pinching:
        return pinch_distance < PINCH_RELEASE_THRESHOLD
    return pinch_distance < PINCH_THRESHOLD


def is_finger_extended(points, tip_index, middle_joint_index):
    """A straight finger's tip is much farther from the wrist than its middle
    joint. A curled finger's tip folds back toward the palm. Comparing these
    two distances works whichever way the hand is rotated."""
    wrist = points[WRIST]
    tip_distance = calculate_distance(wrist, points[tip_index])
    joint_distance = calculate_distance(wrist, points[middle_joint_index])
    return tip_distance > joint_distance * FINGER_EXTENDED_RATIO


def detect_peace_sign(points):
    """Peace sign = index AND middle extended, ring AND pinky folded.
    The thumb is allowed to be anywhere (the pinch check elsewhere makes
    sure it is not touching the index finger)."""
    index_up = is_finger_extended(points, INDEX_TIP, INDEX_MIDDLE_JOINT)
    middle_up = is_finger_extended(points, MIDDLE_TIP, MIDDLE_MIDDLE_JOINT)
    ring_up = is_finger_extended(points, RING_TIP, RING_MIDDLE_JOINT)
    pinky_up = is_finger_extended(points, PINKY_TIP, PINKY_MIDDLE_JOINT)
    return index_up and middle_up and not ring_up and not pinky_up


def update_peace_confirmation(state, peace_seen_this_frame):
    """Debounce the peace sign: it must be seen (or missing) for a few frames
    in a row before we believe it. One odd frame cannot start or stop scrolling."""
    if peace_seen_this_frame:
        state.peace_frames += 1
        state.no_peace_frames = 0
    else:
        state.no_peace_frames += 1
        state.peace_frames = 0

    if state.peace_frames >= PEACE_CONFIRM_FRAMES:
        state.peace_confirmed = True
    elif state.no_peace_frames >= PEACE_CONFIRM_FRAMES:
        state.peace_confirmed = False


# ============================================================================
# 7. CURSOR MAPPING + SMOOTHING
# ============================================================================
def clamp_to_screen(state, x, y):
    """Never let a position leave the screen (or touch the very edge)."""
    x = min(max(x, SCREEN_EDGE_MARGIN), state.screen_width - 1 - SCREEN_EDGE_MARGIN)
    y = min(max(y, SCREEN_EDGE_MARGIN), state.screen_height - 1 - SCREEN_EDGE_MARGIN)
    return x, y


def map_hand_to_screen(state, finger_x, finger_y, frame_width, frame_height):
    """Convert a fingertip position in the camera image into a screen position.

    Only the active region is used:
        left edge of region  -> x = 0             top edge    -> y = 0
        right edge of region -> x = screen width  bottom edge -> y = screen height
    np.interp also clamps, so a finger outside the box just pins the cursor
    to the nearest screen edge.

    The frame was already mirrored in the main loop, so "finger moves right
    in the picture" already means "you moved your hand to your right".
    No extra flipping is needed here.
    """
    region_left = ACTIVE_REGION_LEFT * frame_width
    region_right = ACTIVE_REGION_RIGHT * frame_width
    region_top = ACTIVE_REGION_TOP * frame_height
    region_bottom = ACTIVE_REGION_BOTTOM * frame_height

    screen_x = np.interp(finger_x, [region_left, region_right], [0, state.screen_width - 1])
    screen_y = np.interp(finger_y, [region_top, region_bottom], [0, state.screen_height - 1])
    return clamp_to_screen(state, float(screen_x), float(screen_y))


def smooth_cursor(state, target_x, target_y):
    """Exponential moving average with a speed-dependent alpha (see SETTINGS).
    Updates and returns the smoothed position."""
    jump = calculate_distance((target_x, target_y), (state.smooth_x, state.smooth_y))

    # 0.0 when the hand is still ... 1.0 when it is moving fast
    speed = min(jump / FAST_MOVE_PIXELS, 1.0)
    alpha = SMOOTHING_FACTOR + (SMOOTHING_FACTOR_FAST - SMOOTHING_FACTOR) * speed

    state.smooth_x = alpha * target_x + (1 - alpha) * state.smooth_x
    state.smooth_y = alpha * target_y + (1 - alpha) * state.smooth_y
    return state.smooth_x, state.smooth_y


def move_cursor(state, x, y, force=False):
    """Actually move the operating-system cursor.
    Tiny movements are skipped (dead band) so a still hand gives a still cursor."""
    x, y = clamp_to_screen(state, x, y)
    if not force and state.sent_x is not None:
        if calculate_distance((x, y), (state.sent_x, state.sent_y)) < CURSOR_DEADBAND_PIXELS:
            return
    pyautogui.moveTo(int(x), int(y))
    state.sent_x, state.sent_y = x, y


def remember_cursor_position(state, now):
    """Keep a short history of where the cursor has been (for click aiming)."""
    state.cursor_history.append((now, state.smooth_x, state.smooth_y))
    # Throw away entries that are too old to be useful.
    while state.cursor_history and now - state.cursor_history[0][0] > 1.0:
        state.cursor_history.popleft()


def get_cursor_position_before_pinch(state, now):
    """Where was the cursor CLICK_AIM_LOOKBACK seconds ago - i.e. before the
    fingertip started moving to make the pinch?"""
    for timestamp, x, y in state.cursor_history:      # oldest entry first
        if now - timestamp <= CLICK_AIM_LOOKBACK:
            return x, y
    return state.smooth_x, state.smooth_y


def lock_cursor_for_pinch(state, now):
    """Put the cursor back where the user was aiming and hold it there."""
    locked_x, locked_y = get_cursor_position_before_pinch(state, now)
    state.smooth_x, state.smooth_y = locked_x, locked_y
    state.cursor_history.clear()
    move_cursor(state, locked_x, locked_y, force=True)


# ============================================================================
# 8. MOUSE ACTIONS
# ============================================================================
def flash_action(state, text, now):
    """Show a one-shot action on screen for a moment."""
    state.flash_text = text
    state.flash_until = now + ACTION_FLASH_TIME


def handle_click(state, now):
    """One real left click."""
    pyautogui.click()
    flash_action(state, "CLICK", now)


def handle_double_click(state, now):
    """One real operating-system double-click (this is what opens folders)."""
    pyautogui.doubleClick()
    flash_action(state, "DOUBLE CLICK", now)


def start_drag(state, now):
    """Press and HOLD the left mouse button."""
    pyautogui.mouseDown()
    state.mouse_button_is_down = True
    flash_action(state, "DRAG START", now)


def release_mouse_safely(state=None, always=False):
    """THE one place that lets go of the left mouse button.

    * During normal use it only acts if we really are holding the button.
    * With always=True (used whenever the program is shutting down) it sends
      a "button up" no matter what, just in case. An extra "button up" is
      harmless; a missing one leaves the mouse stuck.
    """
    button_is_down = state is not None and state.mouse_button_is_down
    if button_is_down or always:
        # Switch the corner fail-safe off for this one call. Otherwise, if the
        # cursor is sitting in the top-left corner (emergency stop!), PyAutoGUI
        # would refuse to send the "button up" - exactly when we need it most.
        failsafe_setting = pyautogui.FAILSAFE
        pyautogui.FAILSAFE = False
        try:
            pyautogui.mouseUp()
        except Exception as error:      # never let cleanup itself crash
            print("WARNING: could not release the mouse button:", error)
        finally:
            pyautogui.FAILSAFE = failsafe_setting
    if state is not None:
        state.mouse_button_is_down = False


def handle_scroll(state, hand_y_fraction):
    """Turn vertical hand movement into mouse-wheel scrolling.

    hand_y_fraction is the hand's height in the camera image (0 = top, 1 = bottom).
    We compare it with an "anchor". Nothing happens until the hand has moved
    more than SCROLL_DEADZONE away from the anchor; then we scroll by that
    amount and move the anchor to the new position.
    Returns the number of notches scrolled (+ up, - down, 0 none).
    """
    # Image y grows DOWNWARD, so anchor - current is positive when the hand moves UP.
    movement = state.scroll_anchor_y - hand_y_fraction
    if abs(movement) < SCROLL_DEADZONE:
        return 0

    state.scroll_anchor_y = hand_y_fraction
    state.scroll_remainder += movement * SCROLL_SENSITIVITY

    notches = int(state.scroll_remainder)       # whole notches only (rounds toward 0)
    if notches != 0:
        pyautogui.scroll(notches * WHEEL_UNITS_PER_NOTCH)   # positive = scroll up
        state.scroll_remainder -= notches
    return notches


# ============================================================================
# 9. THE STATE MACHINE - decides what the hand means, one frame at a time
# ============================================================================
def start_tracking_new_hand(state, pinching_now):
    """Called on the first frame a hand (re)appears."""
    # Start smoothing from where the cursor ALREADY is, so it glides to the
    # finger instead of teleporting.
    current_x, current_y = pyautogui.position()
    state.smooth_x, state.smooth_y = float(current_x), float(current_y)
    state.sent_x, state.sent_y = None, None
    state.cursor_history.clear()

    # If the hand shows up already pinched, do NOT treat that as a new pinch.
    state.is_pinching = pinching_now

    state.peace_frames = 0
    state.no_peace_frames = 0
    state.peace_confirmed = False
    state.state = STATE_POINTING


def handle_hand_lost(state, now):
    """Called every frame in which no hand is visible."""
    if state.state == STATE_NO_HAND:
        return

    # A hand often vanishes for a single frame. Wait a moment (doing nothing
    # at all) before giving up on it.
    if now - state.last_hand_time < HAND_LOST_GRACE_TIME:
        return

    # The hand is really gone: let go of everything. Any click that was still
    # "pending" is thrown away - we never click without a hand in view.
    release_mouse_safely(state)
    state.state = STATE_NO_HAND
    state.is_pinching = False
    state.peace_confirmed = False
    state.gesture_text = "NONE"
    state.action_text = "WAITING FOR HAND"


def update_air_mouse(state, hand, frame_width, frame_height, now):
    """Look at this frame's hand and carry out the right mouse action."""
    points = hand["points"]
    state.confidence = hand["confidence"]
    state.last_hand_time = now

    # ---- Measure the gestures in this frame --------------------------------
    state.pinch_distance = get_pinch_distance(points)
    pinching = detect_pinch(state.pinch_distance, state.is_pinching)

    if state.state == STATE_NO_HAND:
        start_tracking_new_hand(state, pinching)

    pinch_just_started = pinching and not state.is_pinching   # the "edge" we click on
    state.is_pinching = pinching

    # A peace sign never counts while pinching, so the two cannot overlap.
    update_peace_confirmation(state, detect_peace_sign(points) and not pinching)

    # Where the index fingertip is pointing on the screen
    target_x, target_y = map_hand_to_screen(
        state, points[INDEX_TIP][0], points[INDEX_TIP][1], frame_width, frame_height)

    # ---- Act according to the current state --------------------------------
    if state.state == STATE_POINTING:
        if state.peace_confirmed:
            # Peace sign -> start scrolling. The cursor stays where it is.
            state.state = STATE_SCROLLING
            state.scroll_anchor_y = points[MIDDLE_KNUCKLE][1] / frame_height
            state.scroll_remainder = 0.0
        elif pinch_just_started:
            # Pinch began. Freeze the cursor on the target; we do not know
            # yet whether this will be a click, a double-click or a drag.
            state.state = STATE_PINCH_PENDING
            state.pinch_start_time = now
            lock_cursor_for_pinch(state, now)
        elif state.peace_frames > 0:
            # This might be a peace sign forming (not confirmed yet): hold the
            # cursor still for these few frames so it does not wander.
            pass
        else:
            smooth_x, smooth_y = smooth_cursor(state, target_x, target_y)
            move_cursor(state, smooth_x, smooth_y)
            remember_cursor_position(state, now)

    elif state.state == STATE_PINCH_PENDING:
        if not pinching:
            # Released quickly -> it was a tap. Wait to see if a 2nd tap follows.
            state.state = STATE_WAIT_SECOND_PINCH
            state.pinch_release_time = now
        elif now - state.pinch_start_time >= DRAG_HOLD_TIME:
            # Held long enough -> press the button down and start dragging.
            start_drag(state, now)
            state.state = STATE_DRAGGING
            # Remember the gap between the frozen cursor and the fingertip so
            # the dragged item does not jump when movement resumes.
            state.drag_offset_x = state.smooth_x - target_x
            state.drag_offset_y = state.smooth_y - target_y

    elif state.state == STATE_WAIT_SECOND_PINCH:
        if pinch_just_started:
            # Second pinch arrived in time -> real double-click.
            handle_double_click(state, now)
            state.state = STATE_DOUBLE_PINCH_HOLD
        elif now - state.pinch_release_time >= DOUBLE_CLICK_INTERVAL:
            # No second pinch -> it was a single click after all.
            handle_click(state, now)
            state.state = STATE_POINTING

    elif state.state == STATE_DOUBLE_PINCH_HOLD:
        # Nothing more happens until the fingers open again.
        if not pinching:
            state.state = STATE_POINTING

    elif state.state == STATE_DRAGGING:
        if not pinching:
            release_mouse_safely(state)          # drop the item
            flash_action(state, "DROP", now)
            state.state = STATE_POINTING
        else:
            smooth_x, smooth_y = smooth_cursor(
                state, target_x + state.drag_offset_x, target_y + state.drag_offset_y)
            move_cursor(state, smooth_x, smooth_y)

    elif state.state == STATE_SCROLLING:
        if not state.peace_confirmed:
            state.state = STATE_POINTING
        elif state.no_peace_frames == 0:
            # Only scroll on frames where the peace sign is clearly visible,
            # so opening/closing the hand at the end does not scroll.
            handle_scroll(state, points[MIDDLE_KNUCKLE][1] / frame_height)

    update_status_text(state)


def update_status_text(state):
    """Choose the GESTURE and ACTION words shown on screen."""
    labels = {
        STATE_POINTING: ("POINTING", "MOVING CURSOR"),
        STATE_PINCH_PENDING: ("PINCH", "HOLD TO DRAG / RELEASE TO CLICK"),
        STATE_WAIT_SECOND_PINCH: ("PINCH", "CLICK (WAITING FOR 2ND PINCH)"),
        STATE_DOUBLE_PINCH_HOLD: ("DOUBLE PINCH", "DOUBLE CLICK"),
        STATE_DRAGGING: ("DRAG", "DRAGGING"),
        STATE_SCROLLING: ("PEACE", "SCROLLING"),
        STATE_NO_HAND: ("NONE", "WAITING FOR HAND"),
    }
    state.gesture_text, state.action_text = labels[state.state]


# ============================================================================
# 10. ON-SCREEN DISPLAY
# ============================================================================
GREEN, RED, YELLOW, WHITE, BLACK, ORANGE = (
    (0, 220, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255), (0, 0, 0), (0, 140, 255))


def draw_text(frame, text, x, y, colour=WHITE, scale=0.7, thickness=2):
    """Text on a black box so it stays readable on any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (x - 4, y - text_height - 5),
                  (x + text_width + 4, y + baseline + 1), BLACK, -1)
    cv2.putText(frame, text, (x, y), font, scale, colour, thickness, cv2.LINE_AA)


def draw_debug_information(frame, state, hand, fps, now):
    """Draw the active region, the hand skeleton and all the status text."""
    frame_height, frame_width = frame.shape[:2]

    # ---- Active region box --------------------------------------------------
    left = int(ACTIVE_REGION_LEFT * frame_width)
    right = int(ACTIVE_REGION_RIGHT * frame_width)
    top = int(ACTIVE_REGION_TOP * frame_height)
    bottom = int(ACTIVE_REGION_BOTTOM * frame_height)
    cv2.rectangle(frame, (left, top), (right, bottom), YELLOW, 2)
    draw_text(frame, "ACTIVE REGION = WHOLE SCREEN", left + 6, bottom - 10, YELLOW, 0.45, 1)

    # ---- Hand skeleton + pinch line ----------------------------------------
    if hand is not None:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, hand["raw"], mp.solutions.hands.HAND_CONNECTIONS)

        thumb = (int(hand["points"][THUMB_TIP][0]), int(hand["points"][THUMB_TIP][1]))
        index = (int(hand["points"][INDEX_TIP][0]), int(hand["points"][INDEX_TIP][1]))
        pinch_colour = RED if state.is_pinching else GREEN
        cv2.line(frame, thumb, index, pinch_colour, 3)
        cv2.circle(frame, thumb, 8, pinch_colour, -1)
        cv2.circle(frame, index, 11, pinch_colour, -1)     # the "pointer"
        cv2.circle(frame, index, 11, WHITE, 2)

    # ---- Big status lines (readable from the back of the room) --------------
    hand_detected = state.state != STATE_NO_HAND
    draw_text(frame, "HAND: DETECTED" if hand_detected else "HAND: NOT DETECTED",
              10, 30, GREEN if hand_detected else RED, 0.8)
    draw_text(frame, "GESTURE: " + state.gesture_text, 10, 64, WHITE, 0.8)

    # A one-shot action (CLICK) is flashed for a moment in orange.
    if now < state.flash_until:
        draw_text(frame, "ACTION: " + state.flash_text, 10, 98, ORANGE, 0.8)
    else:
        draw_text(frame, "ACTION: " + state.action_text, 10, 98, YELLOW, 0.8)

    cursor_active = state.state in (STATE_POINTING, STATE_DRAGGING)
    draw_text(frame, "CURSOR CONTROL: " + ("ACTIVE" if cursor_active else "PAUSED"),
              10, 128, GREEN if cursor_active else WHITE, 0.6)
    draw_text(frame, "MOUSE BUTTON: " + ("HELD DOWN (DRAGGING)" if state.mouse_button_is_down
                                         else "UP"),
              10, 154, RED if state.mouse_button_is_down else WHITE, 0.6)

    # ---- Small tuning values along the bottom ------------------------------
    region_width_percent = int((ACTIVE_REGION_RIGHT - ACTIVE_REGION_LEFT) * 100)
    draw_text(frame,
              "PINCH DIST: %.2f  (start < %.2f, end > %.2f)"
              % (state.pinch_distance, PINCH_THRESHOLD, PINCH_RELEASE_THRESHOLD),
              10, frame_height - 60, WHITE, 0.5, 1)
    draw_text(frame,
              "FPS: %d   CONFIDENCE: %.2f   STATE: %s" % (fps, state.confidence, state.state),
              10, frame_height - 36, WHITE, 0.5, 1)
    draw_text(frame,
              "REGION: %d%% of cam   SMOOTHING: %.2f-%.2f   SCROLL: %d   ESC/Q = QUIT"
              % (region_width_percent, SMOOTHING_FACTOR, SMOOTHING_FACTOR_FAST,
                 SCROLL_SENSITIVITY),
              10, frame_height - 12, WHITE, 0.5, 1)


def show_frame(frame):
    """Show the frame (optionally enlarged for a classroom)."""
    if DISPLAY_SCALE != 1.0:
        frame = cv2.resize(frame, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
    cv2.imshow(WINDOW_NAME, frame)


def user_wants_to_quit():
    """True if ESC or Q was pressed, or the window was closed with the X."""
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key in (ord("q"), ord("Q")):
        return True
    try:
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            return True
    except cv2.error:
        return True
    return False


# ============================================================================
# 11. MAIN PROGRAM
# ============================================================================
def main():
    # ---- Screen size (detected automatically, never hard-coded) -------------
    try:
        screen_width, screen_height = pyautogui.size()
    except Exception as error:
        print("ERROR: PyAutoGUI could not read the screen size:", error)
        print("Check that you are running on your normal desktop (not a locked")
        print("screen or remote session) and that Python may control the mouse.")
        return

    state = AirMouseState(screen_width, screen_height)

    # Extra safety net: even if Python exits in some unusual way, try to
    # release the mouse button on the way out.
    atexit.register(release_mouse_safely, state, True)

    camera = initialize_camera()
    if camera is None:
        print("ERROR: Could not open webcam.")
        print(" - Close Zoom / Teams / the Camera app (only one program can use it).")
        print(" - Windows Settings > Privacy & security > Camera: allow desktop apps.")
        print(" - Try CAMERA_INDEX = 1 at the top of air_mouse.py.")
        return

    hand_tracker = create_hand_tracker()

    print("Air Mouse is running.  Screen: %d x %d" % (screen_width, screen_height))
    print("Quit: click the camera window and press ESC or Q.")
    print("Emergency stop: push the real mouse into the top-left screen corner.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    if WINDOW_ALWAYS_ON_TOP:
        try:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
        except cv2.error:
            pass                      # not supported everywhere; not important

    fps = 0.0
    previous_frame_time = time.time()
    failed_frames = 0

    # try / finally guarantees the cleanup at the bottom ALWAYS runs:
    # normal quit, webcam failure, Ctrl+C, fail-safe, or an unexpected bug.
    try:
        while True:
            frame_ok, frame = camera.read()
            if not frame_ok:
                # Treat a bad frame like a missing hand, and give up if the
                # camera keeps failing.
                failed_frames += 1
                handle_hand_lost(state, time.time())
                if failed_frames > 30:
                    print("ERROR: The webcam stopped sending pictures.")
                    break
                continue
            failed_frames = 0

            # Mirror the picture so it behaves like a mirror: moving your hand
            # to YOUR right moves it right on screen. Everything after this
            # line (tracking, mapping, drawing) uses the mirrored picture, so
            # the cursor direction is automatically correct.
            frame = cv2.flip(frame, 1)
            frame_height, frame_width = frame.shape[:2]
            now = time.time()

            hand = detect_hand(hand_tracker, frame)
            if hand is None:
                handle_hand_lost(state, now)
            else:
                update_air_mouse(state, hand, frame_width, frame_height, now)

            # Frames per second (smoothed a little so the number is readable)
            frame_time = now - previous_frame_time
            previous_frame_time = now
            if frame_time > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / frame_time)

            draw_debug_information(frame, state, hand, fps, now)
            show_frame(frame)

            if user_wants_to_quit():
                break

    except pyautogui.FailSafeException:
        print("EMERGENCY STOP: the mouse was moved to the top-left corner.")
    except KeyboardInterrupt:
        print("Stopped from the keyboard (Ctrl+C).")
    except Exception as error:
        print("UNEXPECTED ERROR:", repr(error))
        print("If the cursor would not move or click: Windows blocks programs from")
        print("controlling windows that run 'as administrator' (and the lock/UAC")
        print("screens). Try on a normal window, or run PyCharm as administrator.")
    finally:
        # ---- SAFE CLEANUP - always runs -------------------------------------
        release_mouse_safely(state, always=True)   # 1. never leave the button stuck
        camera.release()                           # 2. turn the webcam off
        hand_tracker.close()                       # 3. shut MediaPipe down
        cv2.destroyAllWindows()                    # 4. close the window
        print("Air Mouse closed. Mouse button released, webcam off.")


if __name__ == "__main__":
    main()
