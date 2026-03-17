"""
=============================================================================
 STEP 1 - DATA LOADING & PREPROCESSING
=============================================================================
 Hand Gesture Recognition using CNN  |  LeapGestRecog Dataset
 
 WHAT THIS SCRIPT DOES:
   1. Loads images from the dataset/ folder (each subfolder = one gesture class)
   2. Converts every image to grayscale and resizes it to 64x64 pixels
   3. Normalizes pixel values from [0, 255] -> [0, 1]
   4. One-hot encodes the labels
   5. Demonstrates data augmentation with ImageDataGenerator
   6. Saves preprocessed arrays (X.npy, y.npy) so later scripts can reuse them

 WHY GRAYSCALE?
   The LeapGestRecog images are infrared hand silhouettes - colour adds no
   useful information. Grayscale keeps just 1 channel, reducing memory and
   computation by ~3x compared to RGB.

 WHY 64x64?
   It's a good balance between keeping enough spatial detail for a CNN and
   being small enough to train quickly on a CPU/GPU.

 WHY NORMALIZE?
   Neural networks learn much faster when inputs are in a small, consistent
   range (0-1). Raw pixel values (0-255) cause large gradients that slow
   training and can make the model unstable.
=============================================================================
"""

# -- Imports ------------------------------------------------------------------
import os                          # For walking through directories
import numpy as np                 # Array operations
import cv2                         # OpenCV - image I/O and processing
import matplotlib.pyplot as plt    # Visualisation
from tensorflow.keras.utils import to_categorical  # One-hot encoding
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # Augmentation

# -- Configuration ------------------------------------------------------------
DATASET_DIR  = "dataset"           # Root folder that contains gesture subfolders
IMG_SIZE     = 64                  # Target image dimensions (64x64)
RANDOM_SEED  = 42                  # For reproducibility

# ===============================================================================
# SECTION 1 - LOAD & PREPROCESS IMAGES
# ===============================================================================

def load_dataset(dataset_dir, img_size):
    """
    Walk through the dataset directory, load every image, preprocess it,
    and return arrays of images and their corresponding labels.
    """
    images = []        # Will hold all preprocessed image arrays
    labels = []        # Will hold the integer label for each image
    class_names = []   # Maps integer label -> folder name (e.g. "01_palm")

    # -- Step 1a: Discover gesture classes from top-level folder names ----
    # sorted() ensures consistent label ordering across runs
    gesture_folders = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
    class_names = gesture_folders
    print(f"[INFO] Found {len(class_names)} gesture classes: {class_names}")

    # -- Step 1b: Iterate through every image in every subfolder ----------
    for label_idx, gesture_folder in enumerate(gesture_folders):
        gesture_path = os.path.join(dataset_dir, gesture_folder)

        # Walk recursively - handles both flat folders and subject sub-folders
        for root, dirs, files in os.walk(gesture_path):
            for filename in files:
                # Only process common image formats
                if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    continue

                filepath = os.path.join(root, filename)

                # -- Read the image in grayscale mode -----------------
                img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    print(f"[WARN] Could not read: {filepath}")
                    continue

                # -- Resize to the target dimensions ------------------
                img = cv2.resize(img, (img_size, img_size))

                # -- Normalize pixel values to [0, 1] ----------------
                img = img.astype("float32") / 255.0

                images.append(img)
                labels.append(label_idx)

    # -- Step 1c: Convert lists -> NumPy arrays -------------------------
    X = np.array(images)
    y = np.array(labels)
    print(f"[INFO] Loaded {len(X)} images with shape {X.shape}")

    # Reshape to (N, 64, 64, 1) - Keras Conv2D expects a channel dimension
    X = X.reshape(-1, img_size, img_size, 1)

    # -- Step 1d: One-hot encode the labels -----------------------------
    num_classes = len(class_names)
    y = to_categorical(y, num_classes=num_classes)
    print(f"[INFO] Labels one-hot encoded -> shape {y.shape}")

    return X, y, class_names


# ===============================================================================
# SECTION 2 - DATA AUGMENTATION (DEMONSTRATION)
# ===============================================================================

def create_augmentation_generator():
    datagen = ImageDataGenerator(
        rotation_range=10,        # Randomly rotate images by up to +/-10 degrees
        zoom_range=0.1,           # Randomly zoom in/out by up to 10%
        width_shift_range=0.1,    # Randomly shift image horizontally by up to 10%
        height_shift_range=0.1,   # Randomly shift image vertically by up to 10%
        fill_mode='nearest'       # Fill new pixels created by transforms
    )
    return datagen


# ===============================================================================
# SECTION 3 - VISUALISE SAMPLE IMAGES
# ===============================================================================

def visualise_samples(X, y, class_names, num_samples=10):
    plt.figure(figsize=(15, 3))
    # Pick random indices
    if len(X) < num_samples:
        num_samples = len(X)
    indices = np.random.choice(len(X), num_samples, replace=False)

    for i, idx in enumerate(indices):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(X[idx].squeeze(), cmap='gray')
        label = class_names[np.argmax(y[idx])]
        plt.title(label, fontsize=8)
        plt.axis('off')

    plt.suptitle("Sample Images from the Dataset", fontsize=14)
    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=150)
    print("[INFO] Sample images saved to sample_images.png")


def visualise_augmentation(X, datagen, class_names, y):
    idx = np.random.randint(len(X))
    sample_img = X[idx].reshape(1, IMG_SIZE, IMG_SIZE, 1)
    label = class_names[np.argmax(y[idx])]

    plt.figure(figsize=(12, 3))
    plt.subplot(1, 7, 1)
    plt.imshow(X[idx].squeeze(), cmap='gray')
    plt.title("Original", fontsize=8)
    plt.axis('off')

    # Generate 6 augmented versions
    aug_iter = datagen.flow(sample_img, batch_size=1)
    for i in range(6):
        aug_img = next(aug_iter)[0]
        plt.subplot(1, 7, i + 2)
        plt.imshow(aug_img.squeeze(), cmap='gray')
        plt.title(f"Aug {i+1}", fontsize=8)
        plt.axis('off')

    plt.suptitle(f"Augmentation Demo - Gesture: {label}", fontsize=14)
    plt.tight_layout()
    plt.savefig("augmentation_demo.png", dpi=150)
    print("[INFO] Augmentation demo saved to augmentation_demo.png")


# ===============================================================================
# MAIN
# ===============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  STEP 1 - DATA LOADING & PREPROCESSING")
    print("=" * 60)

    X, y, class_names = load_dataset(DATASET_DIR, IMG_SIZE)

    np.save("X.npy", X)
    np.save("y.npy", y)
    np.save("class_names.npy", np.array(class_names))
    print(f"\n[INFO] Saved preprocessed data:")
    print(f"       X.npy          -> {X.shape}")
    print(f"       y.npy          -> {y.shape}")
    print(f"       class_names.npy -> {class_names}")

    visualise_samples(X, y, class_names)
    datagen = create_augmentation_generator()
    visualise_augmentation(X, datagen, class_names, y)

    print("\n[DONE] Step 1 complete! Proceed to step2_build_model.py")
