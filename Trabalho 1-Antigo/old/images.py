import cv2 as cv
import numpy as np
import sys

from cv2.typing import MatLike

type Image = MatLike


def load_image(path: str, rgb: int) -> Image:
    """
    Carrega uma imagem do dispositivo, caso seja possível. 

    Caso não seja possível carregá-la, termina a execução do progrma.

    Arguments:
        path (str): O caminho do arquivo.
        rgb (int): Flag que determina se a imagem deve ser carregada em cores.

    Returns:
        Image: A imagem como uma matriz de píxeis.
    """
    image = cv.imread(path, rgb | cv.IMREAD_GRAYSCALE)

    if image is None:
        print('Erro: não foi possível carregar a imagem.')
        sys.exit()
    
    return image


def save_image(path: str, image: Image) -> None:
    """
    Salva uma imagem no dispositivo, caso seja possível. 

    Caso não seja possível salvá-la, termina a execução do progrma.

    Arguments:
        path (str): O caminho do arquivo.
        image (Image): A imagem como uma matriz de píxeis.
    """
    success = cv.imwrite(path, image)

    if not success:
        print('Erro: não foi possível salvar a imagem.')
        sys.exit()


def reduce_rows(image: Image) -> Image:
    """
    Remove linhas de forma intercalada.

    Arguments:
        image (Image): A imagem como uma matriz de píxeis.
    
    Returns:
        Image: A imagem com linhas removidas.
    """
    result = image
    i = 1

    while i < result.shape[0]:
        result = np.delete(result, i, 0)
        i += 1

    return result


def reduce_cols(image: Image) -> Image:
    """
    Remove colunas de forma intercalada.

    Arguments:
        image (Image): A imagem como uma matriz de píxeis.
    
    Returns:
        Image: A imagem com colunas removidas.
    """
    result = image
    i = 1

    while i < result.shape[1]:
        result = np.delete(result, i, 1)
        i += 1

    return result


def reduce_image(image: Image) -> Image:
    """
    Remove linhas e colunas de forma intercalada.

    Arguments:
        image (Image): A imagem como uma matriz de píxeis.
    
    Returns:
        Image: A imagem com linhas e colunas removidas.
    """
    return reduce_cols(reduce_rows(image))


def increase_rows(image: Image):
    """
    Adiciona linhas de forma intercalada, usando a média das linhas existentes.

    Arguments:
        image (Image): A imagem como uma matriz de píxeis.
    
    Returns:
        Image: A imagem com linhas adicionadas.
    """
    result = image
    i = 1
    
    while i < result.shape[0]:
        line = (result[i, :] / 2) + (result[i - 1, :] / 2)
        result = np.insert(result, i, line, 0)

        i += 2
    
    result = np.append(result, result[-1:, :], 0)
    
    return result

def increase_cols(image: Image):
    """
    Adiciona colunas de forma intercalada, usando a média das linhas existentes.

    Arguments:
        image (Image): A imagem como uma matriz de píxeis.
    
    Returns:
        Image: A imagem com colunas adicionadas.
    """
    result = image
    i = 1
    
    while i < result.shape[1]:
        line = (result[:, i] / 2) + (result[:, i - 1] / 2)
        result = np.insert(result, i, line, 1)

        i += 2
    
    result = np.append(result, result[:, -1:], 1)
    
    return result


def increase_image(image: Image):
    """
    Adiciona linhas e colunas de forma intercalada, usando a média das linhas existentes.

    Arguments:
        image (Image): A imagem como uma matriz de píxeis.
    
    Returns:
        Image: A imagem com linhas e colunas adicionadas.
    """
    return increase_cols(increase_rows(image))
