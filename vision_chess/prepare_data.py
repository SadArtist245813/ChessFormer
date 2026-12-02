"""Make a bounded, leakage-audited image dataset from moves_uci Parquet games.

Called by the dataset preparation cell in vision_harness.ipynb.
"""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
import sqlite3
import time

import chess
import numpy as np
import pyarrow.parquet as pq

from .actions import ACTIONS, ACTION_TO_ID, legal_ids, metadata
from .render import IMAGE_SIZE, render_board


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def game_split(game_id, seed):
    value = int(digest(f'{seed}:{game_id}')[:12], 16) / 16 ** 12
    return 'test' if value < .1 else 'validation' if value < .2 else 'train'


def prepare(source, output, max_games=5000, positions_per_game=4, min_ply=20,
            max_ply=160, seed=42):
    source, output = Path(source), Path(output)
    if max_games < 3 or positions_per_game < 1 or min_ply < 0 or max_ply <= min_ply:
        raise ValueError('Need >=3 games, positive samples, and max_ply > min_ply >= 0.')
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'positions.sqlite'
    if path.exists():
        raise FileExistsError(f'{path} already exists. Use a new output directory.')
    started = time.perf_counter()
    db = sqlite3.connect(path)
    db.execute('CREATE TABLE positions (key TEXT PRIMARY KEY, split TEXT, game_id TEXT, fen TEXT, target INTEGER, meta BLOB, legal BLOB, image BLOB)')
    stats = {'duplicate_games': 0, 'within_split_duplicates': 0, 'cross_split_conflicts': 0,
             'short_games': 0, 'source_rows_seen': 0, 'seed': seed}
    seen_games = set()
    try:
        with pq.ParquetFile(source) as parquet:
            if 'moves_uci' not in parquet.schema_arrow.names:
                raise ValueError('Source must contain moves_uci.')
            total = parquet.metadata.num_rows
            selected = set(random.Random(seed).sample(range(total), min(total, max_games)))
            last = max(selected) if selected else -1
            offset = 0
            for batch in parquet.iter_batches(batch_size=256, columns=['moves_uci']):
                for moves in batch.column(0).to_pylist():
                    row = offset
                    offset += 1
                    if row not in selected:
                        continue
                    stats['source_rows_seen'] += 1
                    if not moves:
                        stats['short_games'] += 1
                        continue
                    game_id = digest(' '.join(moves))
                    if game_id in seen_games:
                        stats['duplicate_games'] += 1
                        continue
                    seen_games.add(game_id)
                    split = game_split(game_id, seed)
                    choices = list(range(min_ply, min(max_ply, len(moves))))
                    if not choices:
                        stats['short_games'] += 1
                        continue
                    plies = set(random.Random(int(game_id[:16], 16) + seed).sample(choices, min(len(choices), positions_per_game)))
                    board = chess.Board()
                    for ply, uci in enumerate(moves):
                        move = chess.Move.from_uci(uci)
                        if move not in board.legal_moves:
                            raise ValueError(f'Illegal source move at row {row}, ply {ply}: {uci}')
                        if ply in plies:
                            # Conservative: remove shared board/turn/rights/EP states even
                            # if clocks, repetition history, or recorded targets differ.
                            key = digest(' '.join(board.fen(en_passant='legal').split()[:4]))
                            existing = db.execute('SELECT split FROM positions WHERE key=?', (key,)).fetchone()
                            if existing:
                                if existing[0] != split:
                                    db.execute("UPDATE positions SET split='conflict' WHERE key=?", (key,))
                                    stats['cross_split_conflicts'] += 1
                                else:
                                    stats['within_split_duplicates'] += 1
                            else:
                                reps = 2 if board.is_repetition(3) else int(board.is_repetition(2))
                                mask = np.zeros(len(ACTIONS), dtype=np.uint8)
                                mask[legal_ids(board)] = 1
                                db.execute('INSERT INTO positions VALUES (?,?,?,?,?,?,?,NULL)',
                                    (key, split, game_id, board.fen(), ACTION_TO_ID[uci],
                                     metadata(board, reps).numpy().tobytes(), np.packbits(mask).tobytes()))
                        board.push(move)
                    if stats['source_rows_seen'] % 500 == 0:
                        db.commit()
                        print(f"Parsed {stats['source_rows_seen']:,} selected games", flush=True)
                if offset > last:
                    break
        db.execute("DELETE FROM positions WHERE split='conflict'")
        db.commit()
        counts = dict(db.execute('SELECT split, count(*) FROM positions GROUP BY split'))
        if any(counts.get(split, 0) < 1 for split in ('train', 'validation', 'test')):
            raise ValueError('A split is empty. Increase max_games or use more varied games.')
        records = db.execute('SELECT key, fen FROM positions ORDER BY key').fetchall()
        for index, (key, fen) in enumerate(records):
            image = render_board(chess.Board(fen), palette=int(key[:4], 16) % 3)
            stream = BytesIO()
            image.save(stream, format='PNG')
            db.execute('UPDATE positions SET image=? WHERE key=?', (stream.getvalue(), key))
            if (index + 1) % 1000 == 0:
                db.commit()
                print(f'Rendered {index + 1:,}/{len(records):,} positions', flush=True)
        db.commit()
        stats.update(counts=counts, selected_source_rows=sorted(selected), source=str(source.resolve()),
            source_bytes=source.stat().st_size, source_total_rows=total, unique_games=len(seen_games),
            positions_per_game=positions_per_game, min_ply=min_ply, max_ply=max_ply,
            image_size=IMAGE_SIZE, vocabulary=ACTIONS, seconds=time.perf_counter() - started,
            splitting='SHA256 full-game fingerprint, 80/10/10; remove all cross-split state conflicts')
        fingerprint = hashlib.sha256()
        fingerprint.update(json.dumps({'counts': counts, 'actions': ACTIONS, 'image_size': IMAGE_SIZE}, sort_keys=True).encode())
        for key, split, fen, target, meta, legal, png in db.execute('SELECT key, split, fen, target, meta, legal, image FROM positions ORDER BY key'):
            fingerprint.update(json.dumps([key, split, fen, target]).encode())
            fingerprint.update(meta)
            fingerprint.update(legal)
            fingerprint.update(hashlib.sha256(png).digest())
        stats['dataset_hash'] = fingerprint.hexdigest()
        (output / 'manifest.json').write_text(json.dumps(stats, indent=2))
        print(json.dumps({k: stats[k] for k in ('counts', 'seconds', 'dataset_hash')}, indent=2))
        return stats
    finally:
        db.close()
