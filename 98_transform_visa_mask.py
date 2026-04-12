# ... existing code ...
import cv2
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

imgpath = r"E:\DeepLearning\Datasets\VisA_20220922\pcb4\Data\Masks\Anomaly\010.png"
img = cv2.imread(imgpath)
print(max(img.flatten()))

# Convert to binary image
# Assuming the mask is already mostly binary, we'll use a threshold to clean it
gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary_img = cv2.threshold(gray_img, 1, 255, cv2.THRESH_BINARY)

assets_dir = "assets"
filename = os.path.basename(imgpath)
binary_filename = os.path.splitext(filename)[0] + "_binary" + os.path.splitext(filename)[1]
cv2.imwrite(os.path.join(assets_dir, binary_filename), binary_img)


# # Display original and binary images
# plt.figure(figsize=(10, 5))

# plt.subplot(1, 2, 1)
# plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
# plt.title('Original Mask')
# plt.axis('off')

# plt.subplot(1, 2, 2)
# plt.imshow(binary_img, cmap='gray')
# plt.title('Binary Mask')
# plt.axis('off')

# plt.show()
# # ... existing code ...
