import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv
import sys

if __name__ == '__main__':
    image = cv.imread('assets/input/Image1.pgm', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()
    
    image_fft = np.fft.fftshift(np.fft.fft2(image))

    u, v = np.meshgrid(np.arange(0, 500), np.arange(0, 333))
    z = (u - 250) ** 2 + (v - 167) ** 2
    r = 16
    k = 0.25

    mask = (z > r ** 2).astype(np.float32)

    sharpened_fft = image_fft * (1 + k * mask)
    sharpened = np.real(np.fft.ifft2(np.fft.ifftshift(sharpened_fft)))

    result = np.clip(sharpened, 0, 255).astype(np.uint8)

    cv.imwrite('assets/output/Image1-sharpened-4.png', result)
