import cv2 as cv
import sys

from images import reduce_image

if __name__ == '__main__':
    portrait = cv.imread('./images/input/portrait.png', cv.IMREAD_GRAYSCALE)

    if portrait is None:
        print('Não foi possível carregar a imagem.')
        sys.exit()

    result = reduce_image(portrait)

    cv.imwrite('./images/output/portrait-reduced.png', result)
