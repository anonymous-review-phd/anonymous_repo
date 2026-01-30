from abc import ABC, abstractmethod
import torch


class AbstractEmbeddingModel(ABC):
    def __init__(self, model_name: str):
        if not model_name:
            raise ValueError("A model identifier must be provided.")
        self.model_name = model_name

    @abstractmethod
    def generate_embeddings(self, texts: list, batch_size: int) -> torch.Tensor:
        """
        Converts a list of text strings into their corresponding embeddings.

        Args:
            texts (list): A list of strings to be encoded.
            batch_size (int): The number of texts to process at a time.

        Returns:
            torch.Tensor: A tensor containing the generated embeddings.
        """
        pass
