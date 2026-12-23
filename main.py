import cv2
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Read image
img = cv2.imread("input_images/road1_converted.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# STEP 2: Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# STEP 3: CLAHE
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)
enhanced = clahe.apply(gray)

# STEP 4: Median Filtering
median = cv2.medianBlur(enhanced, 5)

# STEP 5: Adaptive Thresholding
binary = cv2.adaptiveThreshold(
    median,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    8
)

# STEP 6: Morphological Operations
kernel = np.ones((3, 3), np.uint8)

closing = cv2.morphologyEx(
    binary, cv2.MORPH_CLOSE, kernel
)

opening = cv2.morphologyEx(
    closing, cv2.MORPH_OPEN, kernel
)

# STEP 7: Contour Detection
contours, hierarchy = cv2.findContours(
    opening,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# STEP 8: Filter Contours
result = img_rgb.copy()

detected_count = 0
total_area = 0

for contour in contours:

    area = cv2.contourArea(contour)

    if area > 15:

        cv2.drawContours(
            result,
            [contour],
            -1,
            (255, 0, 0),
            2
        )

        detected_count += 1
        total_area += area

# STEP 9: Calculate area percentage
height, width = gray.shape

total_pixels = height * width

area_percentage = (
    total_area / total_pixels
) * 100

# STEP 10: Display results
print("Total detected regions:", detected_count)

print("Total detected area:", total_area, "pixels")

print("Image area:", total_pixels, "pixels")

print("Detected area percentage:",
      round(area_percentage, 2), "%")

# STEP 11: Display images
images = [
    img_rgb,
    gray,
    enhanced,
    median,
    binary,
    closing,
    opening,
    result
]

titles = [
    "Original Image",
    "Grayscale",
    "CLAHE Enhancement",
    "Median Filtering",
    "Adaptive Thresholding",
    "Morphological Closing",
    "Morphological Opening",
    "Crack Detection"
]

plt.figure(figsize=(16, 10))

for i in range(len(images)):

    plt.subplot(2, 4, i + 1)

    if i == 0 or i == 7:
        plt.imshow(images[i])
    else:
        plt.imshow(images[i], cmap="gray")

    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()

# STEP 12: Save result
cv2.imwrite(
    "output_images/detected_cracks.jpg",
    cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
)