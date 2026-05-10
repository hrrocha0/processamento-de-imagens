import numpy as np
import cv2 as cv
import sys

"""
Remove o padrão moiré da imagem moire.png, usando padding.
"""
if __name__ == '__main__':
    image = cv.imread('assets/input/moire.png', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()
    
    w = image.shape[0]
    h = image.shape[1]

    image = np.pad(image, pad_width=((0, w), (0, h)))

    image_fft = np.fft.fftshift(np.fft.fft2(image))

    cv.imwrite('assets/frequencies/moire-freq-pad.png', np.clip(15 * np.log(np.abs(image_fft) + 1), 0, 255).astype(np.uint8))

    moire_frequencies = [
        [60, 80], [-60, -80],
        [-60, 80], [60, -80],
        [60, 160], [-60, -160], 
        [-60, 160], [60, -160],
    ]
    u, v = np.meshgrid(np.arange(0, 336), np.arange(0, 492))
    z = [(u - 168 - u_moire) ** 2 + (v - 246 - v_moire) ** 2 for [u_moire, v_moire] in moire_frequencies]
    r = 24
    n = 4

    masks = [ 1 / (1 + ((r ** 2) / z[k]) ** n) for k in range(len(moire_frequencies))]

    for mask in masks:
        image_fft = mask * image_fft

    image = np.real(np.fft.ifft2(np.fft.ifftshift(image_fft)))
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    image = image[0 : w, 0: h]

    cv.imwrite('assets/output/moire-removed-padding.png', image)
