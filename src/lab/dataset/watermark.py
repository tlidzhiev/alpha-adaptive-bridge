from typing import Literal

import torch
from datasets import load_dataset
from torch.utils.data import Dataset


class WatermarkDataset(Dataset):
    """
    Watermark removal samples from the Hugging Face dataset built by scripts/process_otr.py.

    Samples are fixed: the same on every epoch and in every run. Images are returned as raw
    uint8 tensors.

    Every item is a dict of uint8 tensors (only the requested columns):
        clean, corrupted, watermark : (3, H, W) in [0, 255]
        alpha                       : (1, H, W) in [0, 255]
        scenario                    : str, one of 'clean', 'semi', 'opaque', 'combined'

    GT follows J = (1 - alpha) * X + alpha * W; watermark is 0 where alpha is 0.
    """

    def __init__(
        self,
        split: Literal['train', 'val', 'test', 'test_easy', 'test_hard'] = 'train',
        repo_id: str = 'tlidzhiev/otr-watermarks',
        columns: list[str] | tuple[str, ...] = ('corrupted', 'alpha', 'watermark'),
        limit: int | None = None,
        shuffle_index: bool = False,
        revision: str | None = None,
        num_proc: int | None = None,
    ) -> None:
        """
        Parameters
        ----------
        split : {'train', 'val', 'test', 'test_easy', 'test_hard'}, optional
            Which split to load. test, test_easy and test_hard share the same clean images and
            differ only in watermark difficulty (see scripts/process_otr.py).
        repo_id : str, optional
            Hugging Face dataset repo. The token is taken from HF_TOKEN or `huggingface-cli login`.
        columns : list[str] | tuple[str,...], optional
            Hub columns to load, a subset of 'clean', 'corrupted', 'alpha', 'watermark',
            'scenario'.
            Columns that are not requested are not decoded.
        limit : int or None, optional
            If not None, keep only the first 'limit' elements.
        shuffle_index : bool, optional
            Shuffle the index with a fixed seed (42).
        revision : str or None, optional
            Branch, tag or commit of the dataset repo, to pin the exact data version.
        num_proc : int or None, optional
            Processes for downloading and preparing the dataset on the first load.
        """

        ds = load_dataset(repo_id, split=split, revision=revision, num_proc=num_proc)
        ds = ds.select_columns(list(columns))
        if shuffle_index:
            ds = ds.shuffle(seed=42)
        if limit is not None:
            ds = ds.select(range(min(limit, len(ds))))

        self.columns = tuple(columns)
        self.ds = ds.with_format('torch')

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.ds[index]
