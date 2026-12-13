import torch


class BaseMetric:
    """
    Base class for all metrics.
    """

    def __init__(self, name: str | None = None, *args, **kwargs) -> None:
        """
        Set the metric name (the class name by default).
        """

        self.name = name if name is not None else type(self).__name__

    def update(self, **kwargs) -> None:
        """
        Update the metric state with batch data.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement update method.')

    def compute(self) -> float | torch.Tensor:
        """
        Compute the metric over all batches since the last reset.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement compute method.')

    def reset(self) -> None:
        """
        Reset the accumulated metric state.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement reset method.')

    def __call__(self, **kwargs) -> float | torch.Tensor:
        """
        Compute the metric for a batch.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement __call__ method.')

    def __str__(self) -> str:
        return f'{type(self).__name__}()'

    def __repr__(self) -> str:
        return self.__str__()


class PerImageMetric(BaseMetric):
    """
    A metric computed per image and averaged over all valid images since the last reset,
    so every image weighs the same regardless of its watermark size.

    Subclasses implement `per_image(**batch) -> torch.Tensor` returning shape `(B,)`,
    using `nan` for samples that should be skipped (e.g. an empty watermark region).
    """

    def __init__(self, name: str | None = None) -> None:
        super().__init__(name=name)
        self.reset()

    def per_image(self, *args, **kwargs) -> torch.Tensor:
        """Metric value of every image in the batch, shape (B,), with NaN for skipped images."""
        raise NotImplementedError(f'{type(self).__name__} must implement per_image method.')

    @torch.no_grad()
    def __call__(self, **kwargs) -> torch.Tensor:
        values = self.per_image(**kwargs)
        valid = values[~values.isnan()]
        return valid.mean() if valid.numel() > 0 else values.new_tensor(0.0)

    @torch.no_grad()
    def update_values(self, values: torch.Tensor) -> None:
        """Accumulate precomputed per-image values of shape (B,), skipping NaNs."""
        valid = values[~values.isnan()]
        self._sum = self._sum + valid.sum()
        self._count += valid.numel()

    @torch.no_grad()
    def update(self, **kwargs) -> None:
        self.update_values(self.per_image(**kwargs))

    def compute(self) -> torch.Tensor | float:
        return self._sum / self._count if self._count > 0 else 0.0

    def reset(self) -> None:
        self._sum: torch.Tensor | float = 0.0
        self._count = 0

    def state(self) -> tuple[float, int]:
        """Accumulated (sum, count) as Python numbers, to send to other processes."""
        return float(self._sum), int(self._count)

    def load_states(self, states: list[tuple[float, int]]) -> None:
        """Replace the state with the sum of `states` (e.g. of all processes, own included)."""
        self._sum = sum(total for total, _ in states)
        self._count = sum(count for _, count in states)
