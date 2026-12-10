# Local File Assistant

A Windows desktop-style chat app for asking questions about local files, making plans, and chatting with a local Ollama model. The source includes a FastAPI backend, SQLite chat storage, local document readers, and a browser-based interface.

## Run locally

1. Install Python and Ollama.
2. Pull a compatible local model, for example `qwen3.5:4b`.
3. Create and activate a virtual environment, then install `requirements.txt`.
4. Run `start_app.bat` on Windows, or start the FastAPI app with Uvicorn.

File extraction and model requests are configured for local processing. Check `main.py` and the setup scripts before adapting the app to another machine.

## Keep runtime data out of Git

Chat databases, attachments, environment files, downloaded models, logs, and generated media should stay local. `.gitignore` excludes common runtime and secret-bearing files.

This source-only copy does not include personal branding, assistant persona text, image assets, model files, chat history, or attachment data.

## License

No license is included. Choose one before granting others permission to reuse, modify, or distribute the code.
