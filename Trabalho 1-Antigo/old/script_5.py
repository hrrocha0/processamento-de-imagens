from old.images import *

if __name__ == '__main__':
    image = load_image('./examples/input/Image1.pgm', 0)
    kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32)

    filter_image = cv.filter2D(image, -1, kernel)
    sharpened_image = image.astype(np.float32) - filter_image.astype(np.float32)
    result = np.clip(sharpened_image, 0, 255).astype(np.uint8)

    save_image('./examples/output/Image1-sharpened-1.png', result)
