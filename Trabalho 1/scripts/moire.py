import numpy as np
import cv2 as cv
import sys

"""
Remove o padrão moiré da imagem moire.png, sem usar padding.
"""
if __name__ == '__main__':
    image = cv.imread('assets/input/moire.png', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()

    image_fft = np.fft.fftshift(np.fft.fft2(image))

    cv.imwrite('assets/frequencies/moire-freq.png', np.clip(15 * np.log(np.abs(image_fft) + 1), 0, 255).astype(np.uint8))

    moire_frequencies = [
        [30, 40], [-30, -40],
        [-30, 40], [30, -40],
        [30, 80], [-30, -80], 
        [-30, 80], [30, -80],
    ]
    u, v = np.meshgrid(np.arange(0, 168), np.arange(0, 246))
    z = [(u - 84 - u_moire) ** 2 + (v - 123 - v_moire) ** 2 for [u_moire, v_moire] in moire_frequencies]
    r = 12
    n = 4

    masks = [ 1 / (1 + ((r ** 2) / z[k]) ** n) for k in range(len(moire_frequencies))]

    for mask in masks:
        image_fft = mask * image_fft

    image = np.real(np.fft.ifft2(np.fft.ifftshift(image_fft)))
    image = np.clip(image, 0, 255).astype(np.uint8)

    cv.imwrite('assets/output/moire-removed.png', image)
