import matplotlib.pyplot as plt
import cv2 as cv
import sys

from old.images import reduce_image

if __name__ == '__main__':
    image = cv.imread('./examples/input/q1.png', cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()

    result = reduce_image(image)

    cv.imwrite('./examples/output/q1-reduced.png', result)

    # plt.imshow(result)
    # plt.show()
