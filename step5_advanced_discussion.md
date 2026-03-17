# =============================================================================
#  STEP 5 — ADVANCED DISCUSSION
# =============================================================================
#  Hand Gesture Recognition using CNN  |  LeapGestRecog Dataset
# =============================================================================

## 1. Real-World Challenges of Webcam Gesture Recognition

When moving from the controlled LeapGestRecog dataset to a live webcam,
several challenges dramatically affect accuracy:

### Lighting Variations
- **Problem:** The LeapGestRecog images were captured with a near-infrared
  Leap Motion sensor under consistent lighting. A standard webcam is
  affected by ambient light — shadows, bright spots, and colour temperature
  changes alter hand appearance.
- **Impact:** The model was trained on uniformly-lit grayscale images. If
  your room lighting changes, the contrast and brightness of the hand will
  shift, potentially confusing the model.
- **Mitigation:**
  - Apply **adaptive histogram equalisation** (CLAHE) to normalise contrast.
  - **Augment training data** with random brightness and contrast shifts.
  - Use a **desk lamp** pointed at your hand to create consistent lighting.

### Background Noise
- **Problem:** LeapGestRecog images have a clean black background. A webcam
  captures everything — furniture, other people, cluttered desks.
- **Impact:** The CNN may learn to associate background patterns with gesture
  classes instead of focusing on the hand itself.
- **Mitigation:**
  - Use **background subtraction** (e.g., `cv2.createBackgroundSubtractorMOG2()`)
    to isolate the moving hand.
  - Apply **skin-colour segmentation** in HSV colour space.
  - Use a **plain, solid-colour background** (dark backgrounds work best).
  - Draw a fixed **ROI (Region of Interest)** box (as done in Step 4) so the
    model only processes a small, controlled area.

### Hand Orientation & Scale
- **Problem:** Users will hold their hand at different angles, distances, and
  orientations compared to the training images.
- **Impact:** A model trained on top-down palm images may fail when the hand
  is tilted 45° or further from the camera.
- **Mitigation:**
  - **Heavy augmentation:** rotation (±30°), scaling, flipping.
  - Use **MediaPipe Hands** to first detect and normalise the hand region
    before feeding it to the classifier.
  - Collect diverse training data at multiple angles.

### Occlusion & Partial Visibility
- **Problem:** Fingers may be partially hidden behind the palm, or the hand
  may not fully fit within the ROI.
- **Mitigation:** Train on images with partial occlusion; use landmark-based
  models (e.g., MediaPipe) that can handle partial hand visibility.

---

## 2. Transfer Learning with MobileNet

### What is Transfer Learning?
Instead of training a CNN from scratch, we start with a model
(e.g., **MobileNetV2**) that has already been pre-trained on **ImageNet**
(1.4 million images, 1000 classes). This model has already learned rich
visual features — edges, textures, shapes, and objects.

We **freeze** the pre-trained layers (keep their learned weights) and only
train a **new classification head** on top for our 10 gesture classes.

### Why MobileNet?
| Feature                 | Our Custom CNN        | MobileNetV2            |
|-------------------------|-----------------------|------------------------|
| Parameters              | ~600 K                | ~3.4 M (but frozen)    |
| Trainable parameters    | ~600 K                | ~50 K (new head only)  |
| Pre-learned features    | None (random init)    | Rich ImageNet features |
| Training data needed    | A lot                 | Much less              |
| Training time           | 30+ minutes           | 5–10 minutes           |
| Accuracy (typical)      | 90–95%                | 97–99%                 |
| Model size on disk      | ~2–5 MB               | ~14 MB (quantised ~3 MB)|

### Why is MobileNet Good for Edge Devices?
MobileNet uses **depthwise separable convolutions**, which split a standard
convolution into two cheaper operations:
1. **Depthwise:** Apply a single filter per input channel
2. **Pointwise:** A 1×1 convolution to combine channels

This reduces computation by **8–9×** compared to standard convolutions, making
MobileNet ideal for:
- **Smartphones** (on-device inference)
- **Raspberry Pi** / Jetson Nano
- **Browsers** (via TensorFlow.js)
- **Microcontrollers** (via TensorFlow Lite Micro)

### Example Code (Conceptual)
```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model

# Load MobileNetV2 WITHOUT the top classification head
base_model = MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze all pre-trained layers
base_model.trainable = False

# Add our own classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(10, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
```

---

## 3. Mapping Gestures to System Actions

Once the model can reliably recognise gestures, we can map each gesture to
a meaningful system-level action. This turns gesture recognition into a
**gesture-controlled interface**.

### Concept: Gesture → Action Mapping

```
┌──────────────┐          ┌───────────────┐          ┌─────────────────────┐
│  Webcam Feed │  ──────► │  CNN Model    │  ──────► │  Action Dispatcher  │
│  (OpenCV)    │          │  predict()    │          │  (Python logic)     │
└──────────────┘          └───────────────┘          └─────────────────────┘
                                                              │
                                ┌─────────────────────────────┼─────────────────────┐
                                │                             │                     │
                          ┌─────▼─────┐               ┌───────▼──────┐       ┌──────▼──────┐
                          │ "palm"    │               │ "fist"       │       │ "thumb"     │
                          │ → Pause   │               │ → Play       │       │ → Vol Up    │
                          │   Video   │               │   Video      │       │             │
                          └───────────┘               └──────────────┘       └─────────────┘
```

### Example Mapping Table

| Gesture       | System Action                    | Implementation Approach          |
|---------------|----------------------------------|----------------------------------|
| `palm`        | Pause/Play video                 | `pyautogui.press('space')`       |
| `fist`        | Stop / Close application         | `pyautogui.hotkey('alt', 'F4')`  |
| `thumb`       | Volume up                        | `pyautogui.press('volumeup')`    |
| `index`       | Next slide / Next track          | `pyautogui.press('right')`       |
| `l`           | Lock screen                      | `subprocess.run(['rundll32', ...])` |
| `ok`          | Confirm / Enter                  | `pyautogui.press('enter')`       |

### Implementation Approach
```python
import pyautogui
import time

# Define the gesture → action mapping
GESTURE_ACTIONS = {
    "palm":       lambda: pyautogui.press('space'),       # Pause/play
    "fist":       lambda: pyautogui.hotkey('alt', 'F4'),   # Close window
    "thumb":      lambda: pyautogui.press('volumeup'),     # Volume up
    "index":      lambda: pyautogui.press('right'),        # Next
    "ok":         lambda: pyautogui.press('enter'),        # Confirm
}

def dispatch_action(gesture_label, confidence, threshold=0.85):
    """
    Execute the system action mapped to the recognised gesture.
    Only fires if confidence exceeds the threshold to avoid accidental
    triggers.
    """
    if confidence < threshold:
        return  # Not confident enough — do nothing

    action = GESTURE_ACTIONS.get(gesture_label)
    if action:
        action()
        # Cooldown to prevent rapid-fire repeated actions
        time.sleep(1.0)
```

### Important Considerations
- **Cooldown Timer:** Without a delay between actions, a sustained "palm"
  gesture would pause and unpause a video many times per second.
- **Confidence Threshold:** Set a high threshold (e.g., 85%+) to avoid
  accidental triggers from misclassifications.
- **State Machine:** For more robust control, implement a state machine
  that requires a gesture to be held for N consecutive frames before
  triggering an action.
- **Safety:** Be cautious mapping gestures to destructive actions
  (e.g., closing windows). Use multi-gesture confirmation for critical
  actions.
