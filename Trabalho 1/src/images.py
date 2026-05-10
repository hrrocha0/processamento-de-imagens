import numpy as np

from cv2.typing import MatLike

def reduce_rows(image: MatLike) -> MatLike:
    """
    Reduz o tamanho de uma imagem removendo linhas de forma intercalada.

    Arguments:
        image (MatLike): A imagem original.
    
    Returns:
        MatLike: A imagem com linhas removidas.
    """
    reduced = image.astype(np.float32)
    i = 1

    while i < reduced.shape[0]:
        reduced = np.delete(reduced, i, 0)
        i += 1

    result = np.clip(reduced, 0, 255).astype(np.uint8)

    return result


def reduce_cols(image: MatLike) -> MatLike:
    """
    Reduz o tamanho de uma imagem removendo colunas de forma intercalada.

    Arguments:
        image (MatLike): A imagem original.
    
    Returns:
        MatLike: A imagem com colunas removidas.
    """
    reduced = image.astype(np.float32)
    i = 1

    while i < reduced.shape[1]:
        reduced = np.delete(reduced, i, 1)
        i += 1

    result = np.clip(reduced, 0, 255).astype(np.uint8)

    return result


def reduce_image(image: MatLike) -> MatLike:
    """
    Reduz o tamanho de uma imagem usando as funções `reduce_rows` e `reduce_cols`.

    Arguments:
        image (MatLike): A imagem original.
    
    Returns:
        MatLike: A imagem reduzida.
    """
    return reduce_cols(reduce_rows(image))


def enlarge_rows(image: MatLike) -> MatLike:
    """
    Aumenta o tamanho de uma imagem inserindo linhas de forma intercalada, 
    com as médias entre as linhas existentes.

    Arguments:
        image (MatLike): A imagem original.
    
    Returns:
        MatLike: A imagem com linhas inseridas.
    """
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
    """
    Aumenta o tamanho de uma imagem inserindo colunas de forma intercalada, 
    com as médias entre as colunas existentes.

    Arguments:
        image (MatLike): A imagem original.
    
    Returns:
        MatLike: A imagem com colunas inseridas.
    """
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
    """
    Aumenta o tamanho de uma imagem usando as funções `enlarge_rows` e `enlarge_cols`.

    Arguments:
        image (MatLike): A imagem original.
    
    Returns:
        MatLike: A imagem aumentada.
    """
    return enlarge_cols(enlarge_rows(image))
