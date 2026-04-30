import sys

from images import *


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Erro: o caminho do arquivo de entrada não foi fornecido.')
        sys.exit()

    if len(sys.argv) < 3:
        print('Erro: o caminho do arquivo de saída não foi fornecido.')
        sys.exit()
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]

    image = load_image(input_path)
    result = reduce_image(image)

    save_image(output_path, result)
