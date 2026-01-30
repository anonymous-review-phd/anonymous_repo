from __future__ import annotations

import os
import math
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from contextlib import nullcontext
from tqdm.auto import tqdm
from typing import List, Sequence, Union

from src.embedding_model.base_embedding_model import AbstractEmbeddingModel


class JinaEmbeddingModel(AbstractEmbeddingModel):
    def __init__(
            self,
            model_name: str = "jinaai/jina-embeddings-v3",
            task: str = "text-matching",
            dtype: torch.dtype = torch.float16,
            device=None,
            show_progress: bool = True,
            autocast: bool = True,
    ):
        super().__init__(model_name)
        self.task = task
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.show_progress = show_progress
        self.autocast_enabled = autocast and self.device.startswith("cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

        if self.device.startswith("cuda"):
            self.model = self.model.to(dtype=dtype)
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ #
    def _encode_batch(self, texts: Sequence[str]) -> torch.Tensor:
        ctx = (
            torch.autocast(device_type="cuda", dtype=self.model.dtype)
            if self.autocast_enabled
            else nullcontext()
        )
        with torch.no_grad(), ctx:
            try:
                out = self.model.encode(
                    texts,
                    task=self.task,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
            except TypeError:
                # Some versions don't support convert_to_tensor
                out = self.model.encode(
                    texts,
                    task=self.task,
                    show_progress_bar=False,
                )
                if not torch.is_tensor(out):
                    out = torch.from_numpy(np.asarray(out))
        return out.to(self.device)

    # ------------------------------------------------------------------ #
    def generate_embeddings(
            self,
            texts: Union[str, Sequence[str]],
            batch_size: int = 64,
            min_batch_size: int = 1,
            oom_reduce_factor: float = 0.5,
            empty_cache_on_oom: bool = True,
    ) -> np.ndarray:

        if isinstance(texts, str):
            texts = [texts]
        n = len(texts)
        base_bs = max(min_batch_size, batch_size)

        pbar = (
            tqdm(total=n, desc="Encoding", unit="sent")
            if self.show_progress else nullcontext()
        )

        embeds: List[torch.Tensor] = []

        with pbar as bar:
            i = 0
            while i < n:
                curr_bs = base_bs
                while True:
                    end = min(i + curr_bs, n)
                    batch = texts[i:end]
                    try:
                        emb = self._encode_batch(batch)
                        embeds.append(emb)
                        if self.show_progress:
                            bar.update(len(batch))
                        i = end  # advance
                        break  # success → leave inner while
                    except torch.cuda.OutOfMemoryError as e:
                        if not self.device.startswith("cuda"):
                            raise  # On CPU this is unexpected; re-raise.
                        if empty_cache_on_oom:
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()
                        # Shrink batch
                        new_bs = max(min_batch_size, int(math.floor(curr_bs * oom_reduce_factor)))
                        if new_bs >= curr_bs:
                            # Already at min_batch_size and still OOM → give up.
                            raise RuntimeError(
                                f"Still out of memory at batch_size={curr_bs}. "
                                "Try lowering base batch_size or use CPU."
                            ) from e
                        curr_bs = new_bs
                    except RuntimeError as e:
                        # Some OOMs come as generic RuntimeError with 'out of memory' text.
                        if "out of memory" in str(e).lower() and self.device.startswith("cuda"):
                            if empty_cache_on_oom:
                                torch.cuda.empty_cache()
                                torch.cuda.ipc_collect()
                            new_bs = max(min_batch_size, int(math.floor(curr_bs * oom_reduce_factor)))
                            if new_bs >= curr_bs:
                                raise RuntimeError(
                                    f"Still out of memory at batch_size={curr_bs}. "
                                    "Try lowering base batch_size or use CPU."
                                ) from e
                            curr_bs = new_bs
                        else:
                            raise  # not a memory error, bubble up

        return (
            torch.cat(embeds, dim=0)
            .to("cpu", dtype=torch.float32, copy=False)
            .numpy()
        )
