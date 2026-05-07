from old.images import *

if __name__ == '__main__':
    image = load_image('./examples/input/q1-rgb.png', 1)
    result = increase_image(image)

    save_image('./examples/output/q1-increased-rgb.png', result)
