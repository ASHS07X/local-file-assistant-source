# Local File Assistant local tests

Install the test dependencies when online:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Run the Python and browser logic tests:

```powershell
.venv\Scripts\python.exe -m pytest -q
node --test tests\speech.test.mjs tests\ui_state.test.mjs
```

Python tests use a temporary Local AppData directory and mocked Ollama replies. They do not read or change personal chats, and they do not need Ollama running. The JavaScript tests use Node's built-in test runner.
