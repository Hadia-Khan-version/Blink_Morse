# Blink Morse
 
A real-time computer vision tool that translates **Morse code blinked with your eyes** into text, using only a webcam.
 
Short blink = dot, long blink = dash. Pause to finish a letter, pause longer to start a new word.
 
## Features
 
- **Blink detection** using the Eye Aspect Ratio (EAR) from MediaPipe Face Mesh landmarks
- **Auto-calibration** of the EAR threshold per user (open-eye vs. closed-eye measurement)
- **Frame smoothing**: a state change must persist for several frames, which removes flicker
- **Backspace**: 8 quick blinks (the Morse "error" signal) delete the last character
- **Head shake to delete a word**: shake your head left-right to remove the last word
- **On-screen Morse cheat sheet** overlay (toggleable)
- Live HUD showing EAR, eye state, current symbols and decoded text
 
## Requirements
 
- Python **3.10 - 3.12** (recent MediaPipe releases may not support newer versions)
- A webcam
- Packages: `opencv-python`, `numpy`, `mediapipe==0.10.21`
 
> The script uses the `mp.solutions.face_mesh` API, which was removed in newer MediaPipe releases. That is why the version is pinned.
 
## Setup
 
```powershell
# Create and activate a virtual environment (Windows PowerShell)
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
 
# Install dependencies
pip install -r requirements.txt
```
 
On macOS / Linux:
 
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
 
## Usage
 
```bash
python blink_morse.py
```
 
### Calibration (first ~10 seconds)
 
1. Look at the camera with your eyes **open** (3 seconds).
2. Wait for the beep, then **close your eyes** until the second beep.
3. The threshold is set automatically between your open and closed readings.
 
Beeps use `winsound`, so they play on Windows only. On other systems, just follow the on-screen prompts.
 
After calibration the program waits until your eyes have been open for a moment ("arming") before it starts counting blinks.
 
### Writing text
 
| Action | Meaning |
|---|---|
| Short blink (under 0.5 s) | Dot `.` |
| Long blink (0.5 s or more) | Dash `-` |
| Eyes open for ~1.2 s | End of letter |
| Eyes open for ~2.8 s | Space (end of word) |
| 8 quick blinks `........` | Backspace (delete last character) |
| Shake head left-right | Delete last word |
 
### Keyboard controls
 
| Key | Action |
|---|---|
| `q` | Quit |
| `c` | Clear text |
| `r` | Recalibrate |
| `h` | Show / hide the Morse cheat sheet |
 
## How it works
 
1. **Capture** frames from the webcam with OpenCV.
2. **Landmarks**: MediaPipe Face Mesh gives 468+ face points. Six points per eye are used for the EAR:
 
   ```
   EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
   ```
 
   EAR falls sharply when the eye closes.
3. **Calibrate**: median EAR with eyes open and closed gives a personal threshold.
4. **Smooth**: a state change counts only after `CONSEC_FRAMES` consecutive frames.
5. **Time** each closure to classify dot or dash, and time each open gap to find letter and word boundaries.
6. **Decode** the symbol buffer with a Morse lookup table (A-Z, 0-9).
7. **Head shake**: the nose-tip position relative to the cheek landmarks gives a left/right yaw signal. Several direction reversals with enough amplitude inside a short window count as a shake.
 
## Configuration
 
Tunable constants are at the top of `blink_morse.py`.
 
| Constant | Default | Purpose |
|---|---|---|
| `CONSEC_FRAMES` | 2 | Frames a state change must persist |
| `MIN_BLINK` | 0.08 s | Ignore closures shorter than this |
| `DASH_TIME` | 0.50 s | Closure at or above this is a dash |
| `LETTER_GAP` | 1.2 s | Open time that ends a letter |
| `WORD_GAP` | 2.8 s | Open time that adds a space |
| `ERROR_PATTERN` | `........` | Backspace sequence |
| `THRESHOLD_BLEND` | 0.5 | 0 = closed level, 1 = open level |
| `ARM_TIME` | 0.6 s | Eyes-open time required before blinks count |
| `SHAKE_AMPLITUDE` | 0.10 | Minimum head swing (fraction of face width) |
| `SHAKE_REVERSALS` | 3 | Direction changes needed for a shake |
 
## Troubleshooting
 
- **`AttributeError: module 'mediapipe' has no attribute 'solutions'`**: use Python 3.12 and `mediapipe==0.10.21`. Also make sure no file or folder in the project is named `mediapipe`.
- **Too many accidental dots**: raise `MIN_BLINK` (about 0.12) or `CONSEC_FRAMES` (3), and blink more deliberately.
- **Dashes not registering**: lower `DASH_TIME` (about 0.4).
- **Calibration keeps retrying**: improve lighting, face the camera directly, and remove glare on glasses.
- **Head shake not detected / triggering by accident**: adjust `SHAKE_AMPLITUDE` and `SHAKE_REVERSALS`.
- **Webcam not opening**: change `cv2.VideoCapture(0)` to `1` to try another camera.
 
## Limitations
 
- Natural, unintentional blinks can still create stray dots, so deliberate blinking works best.
- Accuracy depends on lighting, camera quality, and glasses.
- Supports letters and digits only (no punctuation).
 
## Ideas for future work
 
- Text-to-speech output (`pyttsx3`)
- Wink-based input (one eye = dash) for easier symbol separation
- Punctuation and prosigns
- Adaptive timing that learns the user's typing speed
 