import cv2 as cv
import sys

from images import enlarge_image

if __name__ == '__main__':
    image = cv.imread('assets/input/portrait-color.png', cv.IMREAD_COLOR)

    if image is None:
        sys.exit()

    enlarged = enlarge_image(image)
    
    cv.imwrite('assets/output/portrait-enlarged-color.png', enlarged)
