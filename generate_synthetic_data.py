import os
import cv2
import numpy as np

os.makedirs("dataset", exist_ok=True)
classes = ["00_palm", "01_l", "02_fist"]
np.random.seed(42)

for cls in classes:
    class_dir = os.path.join("dataset", cls)
    os.makedirs(class_dir, exist_ok=True)
    print(f"Generating synthetic images for {cls}...")
    for i in range(50):
        img = np.zeros((120, 160), dtype=np.uint8)
        noise = np.random.randint(0, 50, (120, 160), dtype=np.uint8)
        img = cv2.add(img, noise)
        center = (80 + np.random.randint(-10, 10), 60 + np.random.randint(-10, 10))
        if "palm" in cls:
            radius = 30 + np.random.randint(-5, 5)
            cv2.circle(img, center, radius, (200), -1)
        elif "l" in cls:
            cv2.line(img, (center[0]-10, center[1]-20), (center[0]-10, center[1]+20), (200), 8)
            cv2.line(img, (center[0]-10, center[1]+20), (center[0]+15, center[1]+20), (200), 8)
        elif "fist" in cls:
            cv2.ellipse(img, center, (25, 20), 0, 0, 360, (200), -1)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        filename = f"img_{i:03d}.png"
        filepath = os.path.join(class_dir, filename)
        cv2.imwrite(filepath, img)

print("Synthetic dataset generation complete.")
