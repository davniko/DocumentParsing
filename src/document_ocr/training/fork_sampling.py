"""Preserve grouped data order when restarting a single-process objective experiment."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from document_ocr.atomic import atomic_publish_json, read_regular_file_bytes

_PLAN = "fork-epoch-order.json"


class _GroupedOrder:
    def __init__(self, sampler: Any, replay: list[int] | None):
        self.sampler = sampler
        self.replay = replay
        self.order: list[int] = []

    def __len__(self) -> int:
        return len(self.sampler)

    def __iter__(self) -> Iterator[int]:
        # LengthGroupedSampler already materializes the permutation. Keep it only
        # for this epoch so a mid-epoch child checkpoint can reproduce its suffix.
        if self.replay is None:
            self.order = list(self.sampler)
        else:
            self.order, self.replay = self.replay, None
        return iter(self.order)


class ForkSamplingMixin:
    """Used only on objective forks, not on ordinary runs or inference."""

    def configure_fork_sampling(self, checkpoint: Path, *, had_evaluation: bool) -> None:
        state = json.loads(read_regular_file_bytes(checkpoint / "trainer_state.json"))
        self._fork_eval_warm = had_evaluation or any(
            "eval_loss" in row for row in state["log_history"]
        )
        self._fork_replay: list[int] | None = None
        strategy = self.args.train_sampling_strategy  # type: ignore[attr-defined]
        if strategy == "group_by_length" and not float(state["epoch"]).is_integer():
            plan = json.loads(read_regular_file_bytes(checkpoint / _PLAN))
            order = plan["indices"]
            n = len(self.train_dataset)  # type: ignore[attr-defined]
            if (
                plan["step"] != state["global_step"]
                or plan["epoch"] != state["epoch"]
                or len(order) != n
                or any(type(i) is not int for i in order)
                or sorted(order) != list(range(n))
            ):
                raise RuntimeError("invalid mid-epoch fork sampler checkpoint")
            self._fork_replay = order

    def _get_train_sampler(self, train_dataset: Any = None) -> Any:
        sampler = super()._get_train_sampler(train_dataset)  # type: ignore[misc]
        if self.args.train_sampling_strategy != "group_by_length":  # type: ignore[attr-defined]
            return sampler
        from transformers.trainer_pt_utils import LengthGroupedSampler

        if not isinstance(sampler, LengthGroupedSampler):
            raise RuntimeError("unexpected grouped sampler on objective fork")
        self._fork_group = _GroupedOrder(sampler, self._fork_replay)
        self._fork_replay = None
        return self._fork_group

    def _get_dataloader(self, *args: Any, **kwargs: Any) -> Any:
        loader = super()._get_dataloader(*args, **kwargs)  # type: ignore[misc]
        if self.args.dataloader_persistent_workers and (  # type: ignore[attr-defined]
            kwargs.get("is_training") or (kwargs.get("dataloader_key") and self._fork_eval_warm)
        ):
            import torch

            # The parent already started its worker pools. Creating replacement
            # workers must not spend an extra draw from the shared CPU RNG used
            # to shuffle the *next* epoch. The tokenized dataset/collator are pure.
            base = loader.base_dataloader
            if base.generator is None:
                base.generator = torch.Generator().manual_seed(self.args.data_seed)  # type: ignore[attr-defined]
        return loader

    def _save_checkpoint(self, *args: Any, **kwargs: Any) -> None:
        super()._save_checkpoint(*args, **kwargs)  # type: ignore[misc]
        if self.args.train_sampling_strategy != "group_by_length":  # type: ignore[attr-defined]
            return
        state = self.state  # type: ignore[attr-defined]
        if float(state.epoch).is_integer():
            return
        directory = Path(self.args.output_dir) / f"checkpoint-{state.global_step}"  # type: ignore[attr-defined]
        atomic_publish_json(
            directory / _PLAN,
            {
                "step": state.global_step,
                "epoch": state.epoch,
                "indices": self._fork_group.order,
            },
        )
