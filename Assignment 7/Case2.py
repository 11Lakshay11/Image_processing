
import cv2

# Read grayscale image
img = cv2.imread("Assignment 7/img.jpg", 0)

if img is None:
    print("Image not found!")
    exit()

# Apply Canny edge detector
edges = cv2.Canny(img, 100, 200)

# Add edges to original image for sharpening
sharpened = cv2.addWeighted(img, 1, edges, 0.5, 0)

# Display images
cv2.imshow("Original Image", img)
cv2.imshow("Canny Edges", edges)
cv2.imshow("Sharpened Image", sharpened)

cv2.waitKey(0)
cv2.destroyAllWindows()
