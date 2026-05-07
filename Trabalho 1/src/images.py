import numpy as np

from cv2.typing import MatLike

def reduce_rows(image: MatLike) -> MatLike:
    reduced = image.astype(np.float32)
    i = 1

    while i < reduced.shape[0]:
        reduced = np.delete(reduced, i, 0)
        i += 1

    result = np.clip(reduced, 0, 255).astype(np.uint8)

    return result


def reduce_cols(image: MatLike) -> MatLike:
    reduced = image.astype(np.float32)
    i = 1

    while i < reduced.shape[1]:
        reduced = np.delete(reduced, i, 1)
        i += 1

    result = np.clip(reduced, 0, 255).astype(np.uint8)

    return result


def reduce_image(image: MatLike) -> MatLike:
    return reduce_cols(reduce_rows(image))


def enlarge_rows(image: MatLike) -> MatLike:
    enlarged = image.astype(np.float32)
    i = 1

    while i < enlarged.shape[0]:
        line = (enlarged[i, :] + enlarged[i - 1, :]) / 2
        enlarged = np.insert(enlarged, i, line, 0)

        i += 2

    enlarged = np.append(enlarged, enlarged[-1:, :], 0)
    result = np.clip(enlarged, 0, 255).astype(np.uint8)

    return result


def enlarge_cols(image: MatLike) -> MatLike:
    enlarged = image.astype(np.float32)
    i = 1

    while i < enlarged.shape[1]:
        line = (enlarged[:, i] + enlarged[:, i - 1]) / 2
        enlarged = np.insert(enlarged, i, line, 1)

        i += 2

    enlarged = np.append(enlarged, enlarged[:, -1:], 1)
    result = np.clip(enlarged, 0, 255).astype(np.uint8)

    return result


def enlarge_image(image: MatLike) -> MatLike:
    return enlarge_cols(enlarge_rows(image))
