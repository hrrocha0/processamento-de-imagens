import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import sys


def main():
    image = cv.imread('images/input/onion.jpg', cv.IMREAD_COLOR_RGB)

    if image is None:
        print('Não foi possível carregar a imagem: onion.jpg')
        sys.exit(-1)
    
    plt.figure(1, (8, 4))
    plt.axis('off')
    plt.imshow(image)
    plt.show()

    pixels = image.reshape((-1, 3)).astype(np.float32)
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 10, 0.85)

    for k in range(2, 8):
        _, labels, centers = cv.kmeans(pixels, k, None, criteria, 10, cv.KMEANS_RANDOM_CENTERS)
            
        centers = np.uint8(centers)
            
        segmented_data = centers[labels.flatten()]
        segmented_image = segmented_data.reshape((image.shape))

        plt.figure(k, (8, 4))
        plt.axis('off')
        plt.imshow(segmented_image)
        plt.show()

        segmented_image = cv.cvtColor(segmented_image, cv.COLOR_RGB2BGR)

        cv.imwrite(f'images/output/onion_segmented_{k}.jpg', segmented_image)


if __name__ == '__main__':
    main()
