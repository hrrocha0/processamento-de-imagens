import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import sys


def main():
    image = cv.imread('images/input/brain.jpg', cv.IMREAD_GRAYSCALE)

    if image is None:
        print('Não foi possível carregar a imagem: brain.jpg')
        sys.exit(-1)

    plt.figure(1, (4, 4))
    plt.axis('off')
    plt.imshow(image, cmap='gray')
    plt.show()

    image_blurred = cv.GaussianBlur(image, (5, 5), 1)
    image_blurred = cv.medianBlur(image_blurred, 5)

    cv.imwrite('images/output/brain-blurred.jpg', image_blurred)

    plt.figure(2, (4, 4))
    plt.axis('off')
    plt.imshow(image_blurred, cmap='gray')
    plt.show()

    histogram = cv.calcHist([image_blurred], [0], None, [256], [0, 256])

    plt.figure(3, (8, 4))
    plt.xlabel('Nível de cinza')
    plt.ylabel('Quantidade de pixels (log)')
    plt.yscale('log')
    plt.plot(histogram)
    plt.show()

    _, image_binary = cv.threshold(image_blurred, 128, 255,  cv.THRESH_BINARY)

    cv.imwrite('images/output/brain-binary.jpg', image_binary)

    plt.figure(4, (4, 4))
    plt.axis('off')
    plt.imshow(image_binary, cmap='gray')
    plt.show()

    SE_disk5 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

    image_morph = cv.morphologyEx(image_binary, cv.MORPH_OPEN, SE_disk5)
    image_morph = cv.morphologyEx(image_morph, cv.MORPH_CLOSE, SE_disk5)

    cv.imwrite('images/output/brain-morph.jpg', image_morph)

    plt.figure(5, (4, 4))
    plt.axis('off')
    plt.imshow(image_morph, cmap='gray')
    plt.show()

    num_labels, labels, stats, _ = cv.connectedComponentsWithStats(image_morph)

    plt.figure(6, (8, 4))
    plt.xlabel('Componente')
    plt.ylabel('Área (log)')
    plt.yscale('log')
    plt.bar(np.arange(1, num_labels), stats[1:, cv.CC_STAT_AREA])
    plt.show()

    brain_tumor = np.zeros_like(image_morph)
    brain_tumor[labels == 2] = 255

    cv.imwrite('images/output/brain-tumor.jpg', brain_tumor)

    plt.figure(7, (4, 4))
    plt.axis('off')
    plt.imshow(brain_tumor, cmap='gray')
    plt.show()


if __name__ == '__main__':
    main()
