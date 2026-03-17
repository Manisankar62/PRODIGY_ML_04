"""
=============================================================================
 STEP 3 - TRAINING & EVALUATION
=============================================================================
 Hand Gesture Recognition using CNN  |  LeapGestRecog Dataset
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from step2_build_model import build_gesture_cnn, IMG_SIZE

BATCH_SIZE    = 64
EPOCHS        = 10      # Reduced for synthetic data demo
PATIENCE      = 5
VALIDATION    = 0.2
RANDOM_SEED   = 42
MODEL_PATH    = "gesture_model.h5"

def load_preprocessed_data():
    print("[INFO] Loading preprocessed data...")
    X = np.load("X.npy")
    y = np.load("y.npy")
    class_names = np.load("class_names.npy", allow_pickle=True)
    print(f"[INFO] X shape: {X.shape}  |  y shape: {y.shape}")
    print(f"[INFO] Classes: {list(class_names)}")
    return X, y, class_names

def split_data(X, y):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=VALIDATION, random_state=RANDOM_SEED, stratify=y.argmax(axis=1)
    )
    print(f"[INFO] Training set  : {X_train.shape[0]} images")
    print(f"[INFO] Validation set: {X_val.shape[0]} images")
    return X_train, X_val, y_train, y_val

def train_model(model, X_train, y_train, X_val, y_val):
    train_datagen = ImageDataGenerator(
        rotation_range=10, zoom_range=0.1, width_shift_range=0.1, height_shift_range=0.1, fill_mode='nearest'
    )
    train_datagen.fit(X_train)

    early_stop = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=1)
    checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)

    print("\n[INFO] Starting training...\n")
    history = model.fit(
        train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=max(1, len(X_train) // BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=[early_stop, checkpoint],
        verbose=1
    )
    return history

def plot_training_curves(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy')
    axes[0].legend()
    axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Model Loss')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("[INFO] Training curves saved to training_curves.png")

def evaluate_model(model, X_val, y_val, class_names):
    y_pred = model.predict(X_val)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_val, axis=1)
    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true_classes, y_pred_classes, target_names=class_names))

if __name__ == "__main__":
    print("=" * 60)
    print("  STEP 3 - TRAINING & EVALUATION")
    print("=" * 60)
    X, y, class_names = load_preprocessed_data()
    X_train, X_val, y_train, y_val = split_data(X, y)
    num_classes = len(class_names)
    model = build_gesture_cnn(num_classes)
    history = train_model(model, X_train, y_train, X_val, y_val)
    plot_training_curves(history)
    evaluate_model(model, X_val, y_val, class_names)
    print(f"\n[INFO] Best model saved to: {MODEL_PATH}")
    print("\n[DONE] Step 3 complete! Proceed to step4_realtime_webcam.py")
