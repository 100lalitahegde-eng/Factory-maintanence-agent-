# Setup checks

Use Python 3.11 or newer and Git. VS Code users can open the repository folder, install the recommended Python extension and select the interpreter in `.venv`.

When started from the Actions tab, the cloud smoke workflow starts Ollama as a loopback service in the runner, pulls `llama3.1:8b` and checks both the terminal CLI and the Python client. It also runs pytest. The runner and its model cache are temporary.

## Local verification

With Python 3.11 and Ollama installed, start the Ollama server and run:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
ollama pull llama3.1:8b
ollama run llama3.1:8b "Say hello!"
python src/test_model.py
```
