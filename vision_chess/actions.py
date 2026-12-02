"""Shared UCI action vocabulary and chess-state metadata; no piece labels as inputs."""
import chess
import torch


def make_actions():
    moves = set()
    for source in chess.SQUARES:
        for target in chess.SQUARES:
            dx = abs(chess.square_file(source) - chess.square_file(target))
            dy = abs(chess.square_rank(source) - chess.square_rank(target))
            if source != target and (dx == 0 or dy == 0 or dx == dy or sorted((dx, dy)) == [1, 2]):
                moves.add(chess.square_name(source) + chess.square_name(target))
            if (chess.square_rank(source), chess.square_rank(target)) in ((6, 7), (1, 0)) and dx <= 1:
                for promotion in 'qrbn':
                    moves.add(chess.square_name(source) + chess.square_name(target) + promotion)
    return sorted(moves)


ACTIONS = make_actions()
ACTION_TO_ID = {move: i for i, move in enumerate(ACTIONS)}
META_DIM = 72  # turn, four castling rights, 65-way en passant, halfmove, repetition count


def square_to_token(square):
    """Image row-major a8..h1, not python-chess's a1..h8."""
    return (7 - chess.square_rank(square)) * 8 + chess.square_file(square)


def metadata(board, repetitions=0):
    values = [float(board.turn == chess.WHITE)]
    values += [float(board.has_kingside_castling_rights(c)) for c in (chess.WHITE, chess.BLACK)]
    values += [float(board.has_queenside_castling_rights(c)) for c in (chess.WHITE, chess.BLACK)]
    ep = [0.0] * 65
    ep[64 if board.ep_square is None else board.ep_square] = 1.0
    values += ep + [min(board.halfmove_clock, 100) / 100, min(repetitions, 2) / 2]
    assert len(values) == META_DIM
    return torch.tensor(values, dtype=torch.float32)


def legal_ids(board):
    return [ACTION_TO_ID[m.uci()] for m in board.legal_moves]
