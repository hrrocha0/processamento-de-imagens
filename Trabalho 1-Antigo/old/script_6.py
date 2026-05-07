from old.images import *

if __name__ == '__main__':
    image = load_image('./examples/input/Image1.pgm', 0)
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)

    blurred_image = cv.GaussianBlur(image, (3, 3), 0.5)
    filter_image = cv.filter2D(blurred_image, -1, kernel)
    sharpened_image = blurred_image.astype(np.float32) - filter_image.astype(np.float32)
    result = np.clip(sharpened_image, 0, 255).astype(np.uint8)

    save_image('./examples/output/Image1-sharpened-2.png', result)
