import numpy as np

from cv2.typing import MatLike

def reduce_rows(image: MatLike) -> MatLike:
    result = image
    i = 1

    while i < result.shape[0]:
        result = np.delete(result, i, 0)
        i += 1

    return result


def reduce_cols(image: MatLike) -> MatLike:
    result = image
    i = 1

    while i < result.shape[1]:
        result = np.delete(result, i, 1)
        i += 1

    return result


def reduce_image(image: MatLike) -> MatLike:
    return reduce_cols(reduce_rows(image))
