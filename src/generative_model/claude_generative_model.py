from src.generative_model.base_generative_model import AbstractGenerativeModel
import anthropic


class ClaudeGenerativeModel(AbstractGenerativeModel):

    def __init__(self, api_key: str = "", model_name: str = "claude-3-5-sonnet-20241022"):

        super().__init__(api_key, model_name)
        client = anthropic.Anthropic(
            api_key=self.api_key,
        )
        self.client = client

    def get_response(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        if hasattr(response, 'completion'):
            return response.completion.strip()
        else:
            return response.content[0].text.strip()
