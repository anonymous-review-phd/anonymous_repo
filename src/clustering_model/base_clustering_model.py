from abc import ABC, abstractmethod
from typing import Tuple

import pandas as pd
import numpy as np


class AbstractClusteringModel(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def perform_clustering(self, features: np.ndarray, data: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Abstract method to cluster data based on the given feature representations.

        Parameters:
            features (np.ndarray): An array of feature embeddings.
            data (pd.DataFrame): A DataFrame containing related data (e.g., documents).

        Returns:
            Tuple[pd.DataFrame, np.ndarray]: A tuple where the first element is the updated DataFrame
                                               with clustering labels and the second element is an array
                                               of clustering probabilities.
        """
        raise NotImplementedError("This method must be overridden by subclasses.")
