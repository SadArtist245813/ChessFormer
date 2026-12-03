"""Meaningful tests on synthetic games; never use the assignment's final test set."""
from dataclasses import replace
from pathlib import Path
import random
import sqlite3

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from vision_chess.actions import ACTIONS, ACTION_TO_ID, META_DIM, legal_ids, metadata, square_to_token
from vision_chess.data import PositionImages
from vision_chess.prepare_data import prepare
from vision_chess.render import render_board, image_tensor
from vision_chess.specialist.model import Specialist, ModelConfig
from vision_chess.generalist.model import Generalist, LoRALinear
from vision_chess.engine import TrainConfig, batch_metrics, load_weights, save_weights, seed_all


def test_action_coverage_and_orientation():
    assert len(ACTIONS) == 1968
    assert len(set(ACTIONS)) == len(ACTIONS)
    assert square_to_token(chess.A8) == 0 and square_to_token(chess.H1) == 63
    for fen in [chess.STARTING_FEN, '4k3/P7/8/8/8/8/7p/4K3 w - - 0 1',
                'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1']:
        board = chess.Board(fen)
        assert len(legal_ids(board)) == board.legal_moves.count()
        assert metadata(board).shape == (META_DIM,)


def test_image_and_specialist_gradients():
    torch.set_num_threads(2)
    board = chess.Board()
    image = render_board(board)
    assert image.size == (112, 112)
    x = image_tensor(image)[None]
    model = Specialist(ModelConfig(width=32, layers=2, heads=4))
    logits = model(x, metadata(board)[None])
    assert logits.shape == (1, 1968)
    model.loss(logits, torch.tensor([ACTION_TO_ID['e2e4']])).backward()
    assert model.patch_embedding.weight.grad.abs().sum() > 0
    assert model.templates.grad.abs().sum() > 0


def test_lora_initial_identity_and_frozen_weights():
    base = torch.nn.Linear(8, 8)
    layer = LoRALinear(base, 2, 4, 0)
    x = torch.randn(3, 8)
    assert torch.equal(layer(x), base(x))
    before = base.weight.detach().clone()
    optimizer = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=.1)
    layer(x).square().mean().backward()
    optimizer.step()
    assert torch.equal(base.weight, before)
    assert layer.B.weight.abs().sum() > 0


def test_actual_dinov2_adapter_and_checkpoint(tmp_path):
    from transformers import Dinov2Config, Dinov2Model
    from vision_chess.generalist.model import ModelConfig as GeneralConfig
    config = Dinov2Config(hidden_size=48, num_hidden_layers=2, num_attention_heads=4,
                          image_size=112, patch_size=14, intermediate_size=96)
    model = Generalist(backbone=Dinov2Model(config))
    model.eval()
    x, meta = torch.randn(2, 3, 112, 112), torch.zeros(2, META_DIM)
    prediction = model(x, meta)
    assert prediction.shape == (2, len(ACTIONS))
    model.loss(prediction, torch.tensor([0, 1])).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n,p in model.named_parameters() if '.B.' in n)
    assert all(p.grad is None for n,p in model.backbone.named_parameters() if '.base.' in n)
    assert len(model.adapter_modules) == 4
    assert not any('.base.' in n for n in model.adapter_state())


def test_metrics_do_not_use_target_to_filter():
    logits = torch.tensor([[10., 5., 2., 1.]])
    batch = {'target': torch.tensor([1]), 'legal': torch.tensor([[False, True, True, True]])}
    assert np.array_equal(batch_metrics(logits, batch), [1, 1, 0, 1])


def random_games(count=50):
    rng = random.Random(91)
    games = []
    for _ in range(count):
        board, moves = chess.Board(), []
        for ply in range(25):
            if board.is_game_over(): break
            move = rng.choice(list(board.legal_moves))
            moves.append(move.uci())
            board.push(move)
        games.append(moves)
    return games


def test_data_preparation_and_split_integrity(tmp_path):
    source = tmp_path / 'games.parquet'
    games = random_games()
    pq.write_table(pa.table({'moves_uci': games + games[:5]}), source)
    stats = prepare(source, tmp_path / 'images', max_games=55, positions_per_game=2, min_ply=8)
    assert stats['duplicate_games'] == 5
    with sqlite3.connect(tmp_path / 'images' / 'positions.sqlite') as db:
        assert not db.execute('SELECT game_id FROM positions GROUP BY game_id HAVING count(DISTINCT split)>1').fetchall()
        assert not db.execute('SELECT key FROM positions GROUP BY key HAVING count(*)>1').fetchall()
    for split in ('train', 'validation', 'test'):
        dataset = PositionImages(tmp_path / 'images', split)
        item = dataset[0]
        assert item['legal'][item['target']]
        assert item['image'].shape == (3,112,112)
    with pytest.raises(FileExistsError):
        prepare(source, tmp_path / 'images')


def test_specialist_checkpoint_roundtrip(tmp_path):
    config = TrainConfig(device='cpu')
    model = Specialist(ModelConfig(width=32, layers=1)).eval()
    path = tmp_path / 'weights.pt'
    save_weights(model, 'specialist', path, 1, config, {'dataset_hash':'smoke'}, {'loss':2.0})
    restored, _ = load_weights(path)
    x, meta = torch.randn(1,3,112,112), torch.zeros(1,META_DIM)
    with torch.no_grad():
        assert torch.equal(model(x,meta), restored(x,meta))
