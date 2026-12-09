import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

try:
    import winsound  # Windows only; used for calibration beeps

    def beep(freq=880, ms=150):
        winsound.Beep(freq, ms)
except ImportError:
    def beep(freq=880, ms=150):
        pass


MORSE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F",
    "--.": "G", "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L",
    "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X",
    "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
}

# Letters first, then digits (for the cheat sheet)
CHEAT = sorted(((v, k) for k, v in MORSE.items()),
               key=lambda kv: (kv[0].isdigit(), kv[0]))

# --- Tunable parameters ---
CONSEC_FRAMES = 2       # frames a state change must persist (anti-flicker)
MIN_BLINK = 0.10        # ignore closures shorter than this (noise)
DASH_TIME = 0.50        # closure >= this = dash, else dot
LETTER_GAP = 2.0        # eyes open this long = letter finished
WORD_GAP = 4.0          # eyes open this long = word finished
ERROR_PATTERN = "......"   # 8 dots = backspace (Morse "error" signal)
THRESHOLD_BLEND = 0.5   # 0 = closed level, 1 = open level (0.5 = midpoint)
ARM_TIME = 0.6          # eyes must stay open this long before blinks count

# Head-shake (delete word) settings
SHAKE_WINDOW = 1.2      # seconds of head movement to analyse
SHAKE_AMPLITUDE = 0.10  # min left-right swing (fraction of face width)
SHAKE_DEADBAND = 0.03   # ignore tiny wobbles when counting direction changes
SHAKE_REVERSALS = 3     # direction changes needed (3 = about two full shakes)
SHAKE_COOLDOWN = 1.5    # seconds before another shake can trigger

# MediaPipe Face Mesh eye landmarks (p1..p6 order for EAR)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
NOSE_TIP, LEFT_CHEEK, RIGHT_CHEEK = 1, 234, 454   # for head-turn (yaw)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def ear(landmarks, idx, w, h):
    p = [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in idx]
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = np.linalg.norm(p[0] - p[3])
    return vertical / (2.0 * horizontal)


def head_yaw(landmarks):
    """Left/right head turn as a fraction of face width (0 = facing camera)."""
    nose = landmarks[NOSE_TIP].x
    left = landmarks[LEFT_CHEEK].x
    right = landmarks[RIGHT_CHEEK].x
    width = abs(right - left)
    if width < 1e-6:
        return None
    return (nose - (left + right) / 2) / width


class HeadShakeDetector:
    """Detects a deliberate left-right head shake from the yaw signal."""

    def __init__(self):
        self.samples = deque()
        self.last_trigger = 0.0

    def reset(self):
        self.samples.clear()

    def update(self, now, yaw):
        if yaw is None:
            self.samples.clear()
            return False
        self.samples.append((now, yaw))
        while self.samples and now - self.samples[0][0] > SHAKE_WINDOW:
            self.samples.popleft()
        if now - self.last_trigger < SHAKE_COOLDOWN or len(self.samples) < 6:
            return False

        values = [v for _, v in self.samples]
        if max(values) - min(values) < SHAKE_AMPLITUDE:
            return False

        baseline = sum(values) / len(values)
        reversals, last_sign = 0, 0
        for v in values:
            dev = v - baseline
            if abs(dev) < SHAKE_DEADBAND:
                continue
            sign = 1 if dev > 0 else -1
            if last_sign and sign != last_sign:
                reversals += 1
            last_sign = sign

        if reversals >= SHAKE_REVERSALS:
            self.last_trigger = now
            self.samples.clear()
            return True
        return False


# ---------------------------------------------------------------------------
# Auto-calibration
# ---------------------------------------------------------------------------
class Calibrator:
    """Measures your open-eye and closed-eye EAR, then sets the threshold."""

    # (name, duration in seconds, on-screen message)
    PHASES = [
        ("ready_open", 1.5, "Look at the camera, eyes OPEN"),
        ("open", 3.0, "Keep eyes OPEN and relaxed..."),
        ("ready_closed", 2.0, "Next: beep, then CLOSE your eyes"),
        ("closed", 3.0, "CLOSE your eyes until the next beep"),
    ]
    CLOSED_GRACE = 0.8  # ignore first part of closed phase (reaction time)

    def __init__(self):
        self.reset()

    def reset(self):
        self.idx = 0
        self.phase_start = None
        self.open_samples = []
        self.closed_samples = []
        self.done = False
        self.error = None
        self.threshold = None

    def update(self, now, value):
        """Feed one EAR sample (or None). Returns (message, progress 0-1)."""
        if self.phase_start is None:
            self.phase_start = now

        name, duration, msg = self.PHASES[self.idx]
        elapsed = now - self.phase_start

        if value is not None:
            if name == "open":
                self.open_samples.append(value)
            elif name == "closed" and elapsed >= self.CLOSED_GRACE:
                self.closed_samples.append(value)

        progress = min(elapsed / duration, 1.0)

        if elapsed >= duration:
            self.idx += 1
            self.phase_start = now
            if self.idx >= len(self.PHASES):
                self._finish()
                beep(600)
            elif self.PHASES[self.idx][0] == "closed":
                beep(1000)

        return msg, progress, name

    def _finish(self):
        self.done = True
        if len(self.open_samples) < 15 or len(self.closed_samples) < 15:
            self.error = "Face not tracked well enough - retrying"
            return
        open_ear = float(np.median(self.open_samples))
        closed_ear = float(np.median(self.closed_samples))
        if open_ear - closed_ear < 0.05:
            self.error = "Open/closed too similar (check lighting) - retrying"
            return
        self.threshold = closed_ear + THRESHOLD_BLEND * (open_ear - closed_ear)
        print(f"Calibrated: open={open_ear:.3f} closed={closed_ear:.3f} "
              f"threshold={self.threshold:.3f}")


# ---------------------------------------------------------------------------
# Blink -> Morse -> text
# ---------------------------------------------------------------------------
class MorseDecoder:
    def __init__(self):
        self.reset_all()

    def reset_all(self):
        self.armed = False          # blinks ignored until eyes seen open
        self.arm_start = None
        self.eye_closed = False
        self.pending = 0            # consecutive frames disagreeing with state
        self.pending_start = 0.0    # time the disagreement began
        self.closed_start = 0.0
        self.open_start = time.time()
        self.symbols = ""
        self.message = ""
        self.letter_done = True

    def clear_text(self):
        self.symbols = ""
        self.message = ""
        self.letter_done = True

    def delete_last_word(self):
        self.symbols = ""
        self.letter_done = True
        text = self.message.rstrip()
        cut = text.rfind(" ")
        self.message = text[:cut + 1] if cut != -1 else ""
        # Re-arm so blinks caused by the shake itself are ignored
        self.armed = False
        self.arm_start = None
        self.eye_closed = False
        self.pending = 0

    def update(self, now, ear_value, threshold):
        if ear_value is None:       # no face: don't let stale counts build up
            self.pending = 0
            if not self.armed:
                self.arm_start = None
            return

        raw_closed = ear_value < threshold

        # Arming: ignore everything until the eyes have been open for ARM_TIME.
        # Prevents a phantom blink (the stray "E") if your eyes are closed
        # when calibration or startup finishes.
        if not self.armed:
            if raw_closed:
                self.arm_start = None
            elif self.arm_start is None:
                self.arm_start = now
            elif now - self.arm_start >= ARM_TIME:
                self.armed = True
                self.open_start = now
            return

        # Frame smoothing: only flip state after CONSEC_FRAMES in a row
        if raw_closed == self.eye_closed:
            self.pending = 0
        else:
            if self.pending == 0:
                self.pending_start = now
            self.pending += 1
            if self.pending >= CONSEC_FRAMES:
                self.pending = 0
                self.eye_closed = raw_closed
                if raw_closed:
                    self.closed_start = self.pending_start
                else:
                    self._on_eye_open(self.pending_start)

        if not self.eye_closed:
            self._check_gaps(now)

    def _on_eye_open(self, t):
        duration = t - self.closed_start
        self.open_start = t
        if duration < MIN_BLINK:
            return

        self.symbols += "-" if duration >= DASH_TIME else "."
        self.letter_done = False

        if self.symbols == ERROR_PATTERN:           # backspace
            self.message = self.message[:-1]
            self.symbols = ""
            self.letter_done = True
        elif len(self.symbols) >= len(ERROR_PATTERN):
            self.symbols = ""                       # too long to be valid: discard

    def _check_gaps(self, now):
        gap = now - self.open_start
        if self.symbols and gap >= LETTER_GAP:
            self.message += MORSE.get(self.symbols, "?")
            self.symbols = ""
            self.letter_done = True
        elif (self.letter_done and self.message
              and not self.message.endswith(" ") and gap >= WORD_GAP):
            self.message += " "


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_cheat_sheet(frame):
    h, w = frame.shape[:2]
    rows, cols = 12, 3
    col_w, row_h, pad = 105, 18, 8
    panel_w = col_w * cols + pad * 2
    panel_h = row_h * (rows + 3) + pad * 2
    x0, y0 = w - panel_w - 10, 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for i, (ch, code) in enumerate(CHEAT):
        c, r = divmod(i, rows)
        x = x0 + pad + c * col_w
        y = y0 + pad + (r + 1) * row_h - 4
        cv2.putText(frame, f"{ch} {code}", (x, y), FONT, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)

    y = y0 + pad + (rows + 1) * row_h
    cv2.putText(frame, f"{ERROR_PATTERN} = backspace", (x0 + pad, y),
                FONT, 0.42, (80, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "shake head = delete word", (x0 + pad, y + row_h),
                FONT, 0.42, (80, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "h: hide", (x0 + pad, y + 2 * row_h),
                FONT, 0.42, (180, 180, 180), 1, cv2.LINE_AA)


def draw_calibration(frame, msg, progress, phase, error, step, total):
    h, w = frame.shape[:2]
    color = (0, 0, 255) if phase in ("closed",) else (0, 255, 255)
    cv2.putText(frame, f"CALIBRATION  (step {step}/{total})", (10, 30),
                FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, msg, (10, 70), FONT, 0.7, color, 2, cv2.LINE_AA)
    # progress bar
    cv2.rectangle(frame, (10, 90), (10 + 300, 105), (80, 80, 80), 1)
    cv2.rectangle(frame, (10, 90), (10 + int(300 * progress), 105), color, -1)
    if error:
        cv2.putText(frame, error, (10, 135), FONT, 0.55, (0, 0, 255), 2, cv2.LINE_AA)


def draw_hud(frame, decoder, avg_ear, threshold):
    h, w = frame.shape[:2]
    ear_txt = f"EAR: {avg_ear:.2f}  (thr {threshold:.2f})" if avg_ear is not None \
        else "No face"
    cv2.putText(frame, ear_txt, (10, 30), FONT, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

    if not decoder.armed:
        state, state_color = "KEEP EYES OPEN (arming...)", (0, 200, 255)
    elif decoder.eye_closed:
        state, state_color = "CLOSED", (0, 0, 255)
    else:
        state, state_color = "OPEN", (0, 255, 0)
    cv2.putText(frame, state, (10, 58), FONT, 0.6, state_color, 2, cv2.LINE_AA)

    cv2.putText(frame, f"Symbols: {decoder.symbols}", (10, 90), FONT, 0.8,
                (255, 200, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Text: {decoder.message[-30:]}", (10, h - 20), FONT, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "q quit | c clear | r recalibrate | h cheat sheet",
                (10, h - 55), FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(0)

    calibrator = Calibrator()
    decoder = MorseDecoder()
    shake = HeadShakeDetector()
    threshold = None
    cal_error = ""
    show_cheat = True

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.time()

        result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        avg_ear = None
        yaw = None
        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark
            avg_ear = (ear(lm, LEFT_EYE, w, h) + ear(lm, RIGHT_EYE, w, h)) / 2
            yaw = head_yaw(lm)

        if threshold is None:
            # ---- calibration mode ----
            msg, progress, phase = calibrator.update(now, avg_ear)
            if calibrator.done:
                if calibrator.error:
                    cal_error = calibrator.error
                    calibrator.reset()
                else:
                    threshold = calibrator.threshold
                    cal_error = ""
                    decoder.reset_all()
                    shake.reset()
            else:
                step = calibrator.idx + 1
                draw_calibration(frame, msg, progress, phase, cal_error,
                                 step, len(Calibrator.PHASES))
        else:
            # ---- running mode ----
            if shake.update(now, yaw):
                decoder.delete_last_word()
            else:
                decoder.update(now, avg_ear, threshold)
            draw_hud(frame, decoder, avg_ear, threshold)
            if show_cheat:
                draw_cheat_sheet(frame)

        cv2.imshow("Blink Morse", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            decoder.clear_text()
        elif key == ord("r"):
            threshold = None
            cal_error = ""
            calibrator.reset()
        elif key == ord("h"):
            show_cheat = not show_cheat

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
