"""
=============================================================================
 STEP 2 - CNN MODEL DEVELOPMENT
=============================================================================
 Hand Gesture Recognition using CNN  |  LeapGestRecog Dataset
=============================================================================
"""

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input

IMG_SIZE = 64     # Must match the size used in step1

def build_gesture_cnn(num_classes):
    model = Sequential([
        Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        Conv2D(filters=32, kernel_size=(3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(filters=64, kernel_size=(3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(filters=128, kernel_size=(3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    print("=" * 60)
    print("  STEP 2 - CNN MODEL ARCHITECTURE")
    print("=" * 60)

    try:
        class_names = np.load("class_names.npy", allow_pickle=True)
        num_classes = len(class_names)
        print(f"[INFO] Detected {num_classes} classes from class_names.npy")
    except FileNotFoundError:
        num_classes = 10
        print(f"[INFO] class_names.npy not found - defaulting to {num_classes} classes")

    model = build_gesture_cnn(num_classes)
    print("\n" + "-" * 60)
    model.summary()
    print("-" * 60)
    print(f"\n[INFO] Total parameters: {model.count_params():,}")
    print("\n[DONE] Step 2 complete! Proceed to step3_train_evaluate.py")
