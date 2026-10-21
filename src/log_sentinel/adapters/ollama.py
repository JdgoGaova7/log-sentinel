import json

import httpx


class OllamaLLM:
    def __init__(self, model: str = "qwen3:4b-instruct", url: str = "http://localhost:11434",
                 num_ctx: int = 15360, temperature: float = 0.0, max_tokens: int = 1024, tracer=None):
        self.name = model
        self.url = url
        # a small model can loop inside a JSON list until the context is full; cap the reply
        self.options = {"num_ctx": num_ctx, "temperature": temperature, "num_predict": max_tokens}
        self.client = httpx.Client(timeout=600)
        self.tracer = tracer

    def json(self, prompt: str, schema: dict, system: str | None = None) -> dict:
        return json.loads(self._chat(prompt, system, schema))

    def text(self, prompt: str, system: str | None = None) -> str:
        return self._chat(prompt, system, None)

    def _chat(self, prompt, system, schema):
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.name, "messages": messages, "stream": False, "think": False, "options": self.options}
        if schema:
            body["format"] = schema
        if not hasattr(self.tracer, "generation"):
            return self._post(body)["message"]["content"]
        with self.tracer.generation(self.name, messages, self.options) as record:
            reply = self._post(body)
            record(reply)
        return reply["message"]["content"]

    def _post(self, body):
        resp = self.client.post(f"{self.url}/api/chat", json=body)
        resp.raise_for_status()
        return resp.json()


class OllamaEmbedder:
    def __init__(self, model: str = "nomic-embed-text", url: str = "http://localhost:11434"):
        self.model = model
        self.url = url
        self.client = httpx.Client(timeout=120)

    def embed(self, texts: list[str], retries: int = 3) -> list[list[float]]:
        # the embedding model shares the GPU with the chat model; loading it can stall a request
        for attempt in range(retries):
            try:
                resp = self.client.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts})
                resp.raise_for_status()
                return resp.json()["embeddings"]
            except httpx.TimeoutException:
                if attempt == retries - 1:
                    raise
