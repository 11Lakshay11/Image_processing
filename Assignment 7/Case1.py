
import cv2
import numpy as np

# Read grayscale image
img = cv2.imread("Assignment 7/img.jpg", 0)

if img is None:
    print("Image not found!")
    exit()

# Apply Sobel filter in X direction
sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)

# Apply Sobel filter in Y direction
sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

# Calculate gradient magnitude
gradient = cv2.magnitude(sobel_x, sobel_y)

# Normalize gradient
gradient = cv2.normalize(gradient, None, 0, 255, cv2.NORM_MINMAX)
gradient = np.uint8(gradient)

# Sharpen the image using detected edges
sharpened = cv2.addWeighted(img, 1, gradient, 0.5, 0)

# Display images
cv2.imshow("Original Image", img)
cv2.imshow("Sobel Edges", gradient)
cv2.imshow("Sharpened Image", sharpened)

cv2.waitKey(0)
cv2.destroyAllWindows()
