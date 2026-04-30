import cv2 as cv
import numpy as np
import sys

from cv2.typing import MatLike


def load_image(path: str) -> MatLike:
    """
    Carrega uma imagem do dispositivo, terminando a execução caso não seja possível.

    Arguments:
        path (str): O caminho do arquivo.
    
    Returns:
        MatLike: A imagem.
    """
    image = cv.imread(path, cv.IMREAD_GRAYSCALE)

    if image is None:
        print('Erro: não foi possível carregar a imagem.')
        sys.exit()
    
    return image


def save_image(path: str, image: MatLike):
    """
    Salva uma imagem no dispositivo, terminando a execução caso não seja possível.

    Arguments:
        path (str): O caminho do arquivo.
        image (MatLike): A imagem a ser salva.
    """
    success = cv.imwrite(path, image)

    if not success:
        print('Erro: não foi possível salvar a imagem.')
        sys.exit()


def reduce_rows(image: MatLike) -> MatLike:
    """ 
    Remove metade das linhas da imagem, de forma intercalada, 
    a partir do índice 1.

    Arguments:
        image (MatLike): A imagem original.

    Returns:
        MatLike: A imagem com metade das linhas removidas.
    """
    return np.delete(image, slice(0, None, 2), 0)


def reduce_cols(image: MatLike) -> MatLike:
    """ 
    Remove metade das colunas da imagem, de forma intercalada, 
    a partir do índice 1.

    Arguments:
        image (MatLike): A imagem original.

    Returns:
        MatLike: A imagem com metade das linhas removidas.
    """
    return np.delete(image, slice(0, None, 2), 1)


def reduce_image(image: MatLike) -> MatLike:
    """ 
    Reduz a imagem a um quarto da imagem original, 
    removendo linhas e depois colunas usando as funções
    `reduce_rows` e `reduce_cols`.

    Arguments:
        image (MatLike): A imagem original.

    Returns:
        MatLike: Uma nova imagem, com um quarto do tamanho.
    """
    return reduce_cols(reduce_rows(image))
