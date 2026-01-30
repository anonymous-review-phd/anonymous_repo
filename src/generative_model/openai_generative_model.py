from src.generative_model.base_generative_model import AbstractGenerativeModel
import openai


class OpenAIGenerativeModel(AbstractGenerativeModel):

    def __init__(self, api_key: str = "", model_name: str = "gpt-4o"):

        super().__init__(api_key, model_name)
        openai.api_key = self.api_key
        self.client = openai

    def get_response(self, prompt: str, system_prompt: str = None) -> str:
        if system_prompt is not None:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        else:
            messages = [{"role": "user", "content": prompt}]
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_object"}
        )
        return response.choices[0].message.content.strip()
