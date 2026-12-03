"""Read identical rendered images and state metadata for both models."""
from io import BytesIO
import json
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .actions import ACTIONS
from .render import image_tensor


class PositionImages(Dataset):
    def __init__(self, folder, split, augment=False, limit=None):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / 'manifest.json').read_text())
        if self.manifest['vocabulary'] != ACTIONS:
            raise ValueError('Dataset vocabulary mismatch.')
        self.path = (self.folder / 'positions.sqlite').resolve()
        with sqlite3.connect(self.path) as db:
            self.keys = [r[0] for r in db.execute('SELECT key FROM positions WHERE split=? ORDER BY key', (split,))]
        if limit:
            self.keys = self.keys[:limit]
        if not self.keys:
            raise ValueError(f'Empty {split} split.')
        self.augment = augment
        self.connection = None

    def __len__(self):
        return len(self.keys)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['connection'] = None
        return state

    def __getitem__(self, index):
        if self.connection is None:
            self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)
        target, meta, legal, png = self.connection.execute(
            'SELECT target, meta, legal, image FROM positions WHERE key=?', (self.keys[index],)).fetchone()
        image = Image.open(BytesIO(png)).convert('RGB')
        mask = np.unpackbits(np.frombuffer(legal, dtype=np.uint8))[:len(ACTIONS)].astype(bool)
        return {'image': image_tensor(image, self.augment),
                'meta': torch.from_numpy(np.frombuffer(meta, dtype=np.float32).copy()),
                'target': torch.tensor(target), 'legal': torch.from_numpy(mask)}
