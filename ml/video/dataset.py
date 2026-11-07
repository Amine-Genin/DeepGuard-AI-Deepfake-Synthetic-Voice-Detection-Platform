"""
Dataset Loader for Video Deepfake Detection (DFDC & FaceForensics++ video frame sequences).
"""

from pathlib import Path
from typing import List, Tuple
import torch
from torch.utils.data import Dataset

from ml.image.dataset import DeepfakeImageDataset


class DeepfakeVideoFrameDataset(DeepfakeImageDataset):
    """
    Loads extracted video frames from `datasets/processed/video/{train,val,test}/{real,fake}/`
    (or falls back to `datasets/processed/image/` when frame crops are shared).
    """

    def __init__(self, split_dir: Path, train: bool = False):
        super().__init__(split_dir=split_dir, train=train)

