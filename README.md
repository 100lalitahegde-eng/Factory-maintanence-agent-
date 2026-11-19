# Factory Maintenance Agent

The service retrieves runbooks and past work orders for a reported equipment fault, then drafts a shift handoff with citations for a reviewer to check and approve. It uses simulated factory data.

The Python package defines the runtime and development dependencies.  
CI runs pytest and verifies that `llama3.1:8b` responds through both the Ollama CLI and Python.
