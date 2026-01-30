from abc import ABC, abstractmethod
import torch
import numpy as np


class AbstractDimReducer(ABC):
    """
    Abstract base class for models that perform dimensionality reduction.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def reduce(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Reduces the dimensionality of the provided tensor.

        Parameters:
            input_tensor (torch.Tensor): A tensor containing high-dimensional data.

        Returns:
            np.ndarray: A NumPy array representing the reduced-dimensional output.
        """
        raise NotImplementedError("Subclasses must implement this method.")
