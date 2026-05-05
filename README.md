# ollama-test

A small terminal UI for chatting with Ollama cloud models.

## Usage

Create an Ollama API key, then run:

```sh
export OLLAMA_API_KEY=your_api_key
go run ./cmd/ollama-tui
```

You can also put `OLLAMA_API_KEY=your_api_key` in a local `.env` file.

The app uses `https://ollama.com/api` by default, loads models from `/api/tags`, lets you pick a model, and streams chat responses from `/api/chat`. After each response it shows last-response tokens per second, input/output/total tokens, available timing fields, and session token totals. If Ollama cloud only returns total duration, token rate is calculated from that instead of showing zero generation time.

Use a different API endpoint with either:

```sh
OLLAMA_BASE_URL=http://localhost:11434/api go run ./cmd/ollama-tui
```

or:

```sh
go run ./cmd/ollama-tui -base-url http://localhost:11434/api
```

## Controls

- `enter`: select a model or send a prompt
- `/`: filter models
- `ctrl+p`: return to the model picker
- `r`: retry after an error
- `q`: quit from the model picker, loading, waiting, or error screen
- `ctrl+c`: quit from anywhere
