import cv2 as cv
import sys

"""
Converte uma imagem para tons de cinza.
"""
if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit()

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    image = cv.imread(input_path, cv.IMREAD_GRAYSCALE)

    if image is None:
        sys.exit()

    cv.imwrite(output_path, image)
