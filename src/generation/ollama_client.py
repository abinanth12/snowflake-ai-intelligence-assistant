
import time

import requests



class OllamaClient:

    def __init__(self, settings):

        self.settings = settings

        self.base_url = settings["base_url"].rstrip("/")

        self.model_name = settings["model_name"]

    def health_check(self):

        response = requests.get(
            f"{self.base_url}/api/tags",
            timeout=10
        )

        response.raise_for_status()

        models = response.json().get("models", [])

        available_models = [
            model["name"]
            for model in models
        ]

        if self.model_name not in available_models:

            raise RuntimeError(
                f"Model not installed: {self.model_name}"
            )

        return True

    def generate(self, prompt, response_schema=None):
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": self.settings["temperature"],
                "num_predict": self.settings["max_tokens"],
                "num_ctx": self.settings["context_window"]
            }
        }
        if response_schema is not None:

            payload["format"] = response_schema
        start_time = time.perf_counter()

        try:

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.settings["timeout_seconds"]
            )

            response.raise_for_status()

        except requests.exceptions.ConnectionError as error:

            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            ) from error

        except requests.exceptions.Timeout as error:

            raise RuntimeError(
                "Ollama generation timed out."
            ) from error

        result = response.json()

        if result.get("error"):

            raise RuntimeError(result["error"])

        elapsed = time.perf_counter() - start_time

        generated_tokens = result.get("eval_count", 0)

        evaluation_seconds = (
            result.get("eval_duration", 0) / 1e9
        )

        tokens_per_second = (
            generated_tokens / evaluation_seconds
            if evaluation_seconds > 0
            else 0
        )

        return {
            "answer": result.get("response", "").strip(),
            "model": self.model_name,
            "generation_seconds": round(elapsed, 4),
            "prompt_tokens": result.get(
                "prompt_eval_count", 0
            ),
            "generated_tokens": generated_tokens,
            "model_load_seconds": round(
                result.get("load_duration", 0) / 1e9,
                4
            ),
            "tokens_per_second": round(
                tokens_per_second, 2
            ),
            "completion_reason": result.get("done_reason")
        }
