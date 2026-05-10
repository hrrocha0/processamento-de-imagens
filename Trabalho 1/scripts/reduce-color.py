import cv2 as cv
import sys

from images import reduce_image

"""
Reduz a imagem portrait-color.png em cores.
"""
if __name__ == '__main__':
    image = cv.imread('assets/input/portrait-color.png', cv.IMREAD_COLOR)

    if image is None:
        sys.exit()

    image = reduce_image(image)
    
    cv.imwrite('assets/output/portrait-reduced-color.png', image)
