import cv2 as cv
import sys

from images import enlarge_image

"""
Aumenta a imagem portrait.png em tons de cinza.
"""
if __name__ == '__main__':
    image = cv.imread('assets/input/portrait.png', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()

    image = enlarge_image(image)
    
    cv.imwrite('assets/output/portrait-enlarged.png', image)
