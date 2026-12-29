
import time
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


def generate_answer(prompt):

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 2048,
            "num_predict": 256,
            "seed": 42
        }
    }

    start_time = time.perf_counter()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    elapsed_time = time.perf_counter() - start_time

    return result, elapsed_time


def main():

    question = "How can I reduce Snowflake warehouse costs?"

    print("Model:", MODEL_NAME)
    print("Question:", question)

    print("\nGenerating answer...\n")

    try:

        result, elapsed_time = generate_answer(question)

        print("Generated answer:")
        print(result["response"])

        print("\nPerformance metrics:")
        print(f"Response time: {elapsed_time:.2f} seconds")

        print(
            "Prompt tokens:",
            result.get("prompt_eval_count", 0)
        )

        print(
            "Generated tokens:",
            result.get("eval_count", 0)
        )

        print(
            "Model loading time:",
            round(result.get("load_duration", 0) / 1e9, 2),
            "seconds"
        )

        eval_count = result.get("eval_count", 0)
        eval_duration = result.get("eval_duration", 0)

        if eval_duration > 0:

            tokens_per_second = (
                eval_count / (eval_duration / 1e9)
            )

            print(
                f"Generation speed: "
                f"{tokens_per_second:.2f} tokens/sec"
            )

        print("Completion reason:", result.get("done_reason"))

    except requests.exceptions.RequestException as error:

        print("Ollama API error:", error)


if __name__ == "__main__":
    main()
