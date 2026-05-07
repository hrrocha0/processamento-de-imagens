import cv2 as cv
import numpy as np
import sys

if __name__ == '__main__':
    image = cv.imread('assets/input/Image1.pgm', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()

    kernel = np.array([
        [0,  1, 0],
        [1, -4, 1],
        [0,  1, 0],
    ], np.float32)

    blurred = cv.GaussianBlur(image, (3, 3), 0.5)
    filter = cv.filter2D(blurred, -1, kernel)

    sharpened = blurred.astype(np.float32) - filter.astype(np.float32)
    result = np.clip(sharpened, 0, 255).astype(np.uint8)

    cv.imwrite('assets/output/Image1-sharpened-2.png', result)
