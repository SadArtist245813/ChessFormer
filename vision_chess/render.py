"""Renders board images from FEN strings and applies photometric augmentation for a better images."""
from functools import lru_cache
from io import BytesIO

import chess
import chess.svg
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


IMAGE_SIZE = 112
SQUARE_SIZE = IMAGE_SIZE // 8
PALETTES = [('#e8dfcf', '#8b7355'), ('#eeeed2', '#769656'), ('#dee3e6', '#788a9a')]


@lru_cache(maxsize=1)
def sprites():
    import resvg_py
    result = {}
    for symbol in 'PNBRQKpnbrqk':
        svg = chess.svg.piece(chess.Piece.from_symbol(symbol), size=SQUARE_SIZE)
        png = resvg_py.svg_to_bytes(svg_string=svg)
        result[symbol] = Image.open(BytesIO(png)).convert('RGBA').resize((SQUARE_SIZE, SQUARE_SIZE))
    return result


def render_board(board, palette=0):
    image = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE))
    draw = ImageDraw.Draw(image)
    light, dark = PALETTES[palette]
    pieces = sprites()
    for row in range(8):
        for col in range(8):
            x, y = col * SQUARE_SIZE, row * SQUARE_SIZE
            draw.rectangle((x, y, x + SQUARE_SIZE - 1, y + SQUARE_SIZE - 1), fill=light if (row + col) % 2 == 0 else dark)
            piece = board.piece_at(chess.square(col, 7 - row))
            if piece:
                image.paste(pieces[piece.symbol()], (x, y), pieces[piece.symbol()])
    return image


def appearance_augmentation(image):
    """Photometric only: preserve every piece, square, and move label."""
    import random
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.9, 1.1))
    image = ImageEnhance.Color(image).enhance(random.uniform(0.85, 1.15))
    return image


def image_tensor(image, augment=False):
    import torch
    if augment:
        image = appearance_augmentation(image)
    values = np.asarray(image, dtype=np.float32).copy() / 255.0
    x = torch.from_numpy(values).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (x - mean) / std
