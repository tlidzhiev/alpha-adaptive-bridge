from collections.abc import Sequence

import torch


class MetricTracker:
    """
    Aggregates metrics from many batches as running averages.
    """

    def __init__(self, *keys: str) -> None:
        """
        Create a tracker for the metric names (including loss names).
        """
        # Totals may be 0-dim tensors, so a device is synced only when a result is read
        self._totals: dict[str, float | torch.Tensor] = dict.fromkeys(keys, 0.0)
        self._counts: dict[str, int] = dict.fromkeys(keys, 0)

    def reset(self) -> None:
        """
        Reset all metrics.
        """
        for key in self._totals:
            self._totals[key] = 0.0
            self._counts[key] = 0

    def update(self, key: str, value: float | torch.Tensor) -> None:
        """
        Add a batch value to the running average of the metric.

        A tensor is accumulated on its device without a host sync; it must be detached.
        """
        self._totals[key] = self._totals[key] + value
        self._counts[key] += 1

    def __getitem__(self, key: str) -> float:
        """
        Return the average of the metric (0.0 if it was never updated).
        """
        count = self._counts[key]
        return float(self._totals[key] / count) if count > 0 else 0.0

    def result(self) -> dict[str, float]:
        """
        Return the average of each metric.
        """
        return {key: self[key] for key in self._totals}

    def keys(self) -> list[str]:
        """
        Return all metric names.
        """
        return list(self._totals)


class GroupedMetricTracker:
    """
    Per-image averages of metrics within groups of images, e.g. watermark scenarios.

    Unlike `MetricTracker`, it takes per-image values of shape (B,) and a group label for each
    image; NaN values (images without the metric region) are skipped, as in `PerImageMetric`.
    """

    def __init__(self) -> None:
        # group -> metric -> running sum / number of valid images (0-dim tensors, no host sync)
        self._sums: dict[str, dict[str, torch.Tensor]] = {}
        self._counts: dict[str, dict[str, torch.Tensor]] = {}
        self._sizes: dict[str, int] = {}  # group -> number of images

    def reset(self) -> None:
        """
        Reset all groups.
        """
        self._sums, self._counts, self._sizes = {}, {}, {}

    def count(self, groups: Sequence[str]) -> None:
        """
        Count the images of the batch in their groups (once per batch, not per metric).
        """
        for group in groups:
            self._sizes[group] = self._sizes.get(group, 0) + 1

    def update(self, key: str, values: torch.Tensor, groups: Sequence[str]) -> None:
        """
        Add per-image values (B,) of the metric to the groups of the images.
        """
        values = values.detach().reshape(-1)
        assert values.numel() == len(groups), (values.shape, len(groups))
        for group in set(groups):
            in_group = torch.tensor([g == group for g in groups], device=values.device)
            valid = in_group & ~values.isnan()
            total = torch.where(valid, values, 0.0).sum()
            sums, counts = self._sums.setdefault(group, {}), self._counts.setdefault(group, {})
            sums[key] = sums.get(key, 0.0) + total
            counts[key] = counts.get(key, 0) + valid.sum()

    def result(self) -> dict[str, dict[str, float]]:
        """
        Return the average of each metric in each group, plus the group size as 'num_images'.

        Metrics without valid images in a group (e.g. watermark metrics on clean images) are
        left out.
        """
        result = {}
        for group in sorted(self._sizes):
            sums, counts = self._sums.get(group, {}), self._counts.get(group, {})
            logs: dict[str, float] = {'num_images': self._sizes[group]}
            for key, total in sums.items():
                count = int(counts[key])
                if count > 0:
                    logs[key] = float(total / count)
            result[group] = logs
        return result
