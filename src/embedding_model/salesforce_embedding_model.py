from src.embedding_model.base_embedding_model import AbstractEmbeddingModel
from transformers import AutoTokenizer, AutoModel
import torch
from torch import Tensor
from tqdm import tqdm


class SalesforceEmbeddingModel(AbstractEmbeddingModel):

    def __init__(self, model_name: str = "Salesforce/SFR-Embedding-2_R"):

        super().__init__(model_name)
        self.embedding_model = AutoModel.from_pretrained(
            model_name,
            device_map="auto",
            load_in_8bit=True,
            trust_remote_code=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def pool_last_token(self, last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        # Determine if sequences are left-padded by checking the last column of the attention mask
        if attention_mask[:, -1].sum() == attention_mask.shape[0]:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths
            ]

    def generate_embeddings(self, texts: list, batch_size: int = 64) -> Tensor:
        all_embeddings = []

        # Set the model to evaluation mode.
        self.embedding_model.eval()

        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc="Encoding Texts", unit="batch"):
                batch_texts = texts[i:i + batch_size]

                # Tokenize the batch of texts.
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                ).to(self.embedding_model.device)

                # Forward pass to obtain model outputs.
                outputs = self.embedding_model(**inputs)
                embeddings = self.pool_last_token(outputs.last_hidden_state, inputs['attention_mask'])

                # Move embeddings to CPU and append.
                all_embeddings.append(embeddings.cpu())

        # Concatenate embeddings from all batches.
        all_embeddings = torch.cat(all_embeddings, dim=0)

        # Optionally clear GPU cache to free up memory.
        torch.cuda.empty_cache()

        return all_embeddings
