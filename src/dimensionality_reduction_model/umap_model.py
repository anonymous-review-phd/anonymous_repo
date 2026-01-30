import torch
from umap import UMAP
import numpy as np

from src.dimensionality_reduction_model.base_dimensionality_reduction_model import AbstractDimReducer


class UmapModel(AbstractDimReducer):
    def __init__(self, n_components: int = 256, n_neighbors: int = 15):
        super().__init__()
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.umap = UMAP(
            n_neighbors=self.n_neighbors,
            n_components=self.n_components,
            min_dist=0.0,
            metric="cosine"
        )

    def reduce(self, input_tensor: torch.Tensor) -> np.ndarray:
        # Convert the torch tensor to a NumPy array if needed.
        if isinstance(input_tensor, torch.Tensor):
            data = input_tensor.cpu().detach().numpy()
        else:
            data = input_tensor
        return self.umap.fit_transform(data)
