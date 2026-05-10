import cv2 as cv
import sys

from images import reduce_image

"""
Reduz a imagem portrait.png em tons de cinza.
"""
if __name__ == '__main__':
    image = cv.imread('assets/input/portrait.png', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()

    image = reduce_image(image)
    
    cv.imwrite('assets/output/portrait-reduced.png', image)
