"""Check that Python can get a reply from the loopback Ollama server."""

import sys

import requests

MODEL = "llama3.1:8b"
URL = "http://localhost:11434/api/generate"


def main() -> int:
    payload = {
        "model": MODEL,
        "prompt": "Write a short 3-word greeting.",
        "stream": False,
    }
    print("Sending request to Ollama...")
    try:
        response = requests.post(URL, json=payload, timeout=(5, 300))
        response.raise_for_status()
        result = response.json()
        reply = result.get("response") if isinstance(result, dict) else None
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("Ollama returned an empty or invalid reply.")
    except requests.exceptions.ConnectionError as error:
        print(f"Could not connect to Ollama at {URL}: {error}", file=sys.stderr)
        return 1
    except (requests.exceptions.RequestException, ValueError) as error:
        print(f"Ollama request failed: {error}", file=sys.stderr)
        return 1

    print(f"Model Reply: {reply.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
