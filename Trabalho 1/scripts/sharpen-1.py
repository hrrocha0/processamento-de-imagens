import cv2 as cv
import numpy as np
import sys

"""
Aguça a imagem Image1.pgm com filtro laplaciano de centro -8.
"""
if __name__ == '__main__':
    image = cv.imread('assets/input/Image1.pgm', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()

    mask = np.array([
        [1,  1, 1],
        [1, -8, 1],
        [1,  1, 1],
    ], np.float32)

    filter = cv.filter2D(image, -1, mask)

    image = image.astype(np.float32) - filter.astype(np.float32)
    image = np.clip(image, 0, 255).astype(np.uint8)

    cv.imwrite('assets/output/Image1-sharpened-1.png', image)
