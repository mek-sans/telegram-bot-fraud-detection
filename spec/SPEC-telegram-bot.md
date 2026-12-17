# Spec: Telegram Bot (`telegram-bot`) — V1

## Objective
Build the Telegram bot client that lets users send or forward suspicious messages in a 1-on-1 chat, calls `prediction-api` (`POST /predict`), and replies with a clear, user-friendly classification (`Legitimate`, `Spam`, or `Scam`), confidence score, and explanation.

### User Stories / Acceptance Criteria
- As a user, I can send `/start` or `/help` to learn how to forward or paste messages and what each category means.
- As a user, I can forward or send any text message (including a media caption) to the bot and receive the predicted label, confidence percentage, and explanation summary from `prediction-api`.
- As a user, if I send an unsupported message type (e.g., sticker or voice note with no text/caption), the bot politely asks me to send or forward a text message.
- As a user, if `prediction-api` is offline or returns `503` (model not loaded), the bot replies with a clear, friendly error instead of crashing.
- As a developer, I can run the bot locally with long polling (`run_polling`) using `TELEGRAM_BOT_TOKEN` from `.env`, without needing cloud hosting or webhooks.

## Tech Stack
- **Language:** Python 3.11+
- **Bot Framework:** `python-telegram-bot>=21.0`
- **HTTP Client:** `httpx>=0.27.0` (`httpx.AsyncClient` to call `prediction-api`)
- **Env Config:** `python-dotenv>=1.0.0` (loads `.env` locally; `.env` is gitignored, `.env.example` is committed)
- **Testing & Linting:** `pytest>=8.0`, `pytest-asyncio` (or `anyio`), `ruff>=0.6`

## Commands
```bash
# 1. Start the prediction API (Terminal 1)
uv run uvicorn src.prediction_api.main:app --port 8000

# 2. Configure .env (first time only)
cp .env.example .env   # then set TELEGRAM_BOT_TOKEN=<your-botfather-token>

# 3. Start the Telegram bot with long polling (Terminal 2)
uv run python -m src.telegram_bot.main

# 4. Run tests and lint
uv run pytest tests/telegram_bot -v
uv run ruff check src/telegram_bot tests/telegram_bot
```

## Configuration (environment variables)
| Variable | Default | Purpose |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | *(required)* | Bot token from `@BotFather` |
| `PREDICTION_API_URL` | `http://127.0.0.1:8000` | Base URL of `prediction-api` |
| `PREDICTION_API_TIMEOUT` | `10.0` | HTTP request timeout in seconds |

## Project Structure
```text
.env.example                     # Template for TELEGRAM_BOT_TOKEN and PREDICTION_API_URL
src/
└── telegram_bot/
    ├── __init__.py
    ├── config.py                # Loads .env settings; raises clear error if token missing
    ├── api_client.py            # Async client calling GET /health and POST /predict
    ├── formatter.py             # Formats PredictionResponse into clean Telegram reply text
    ├── handlers.py              # /start, /help, text/caption message handlers
    └── main.py                  # Builds python-telegram-bot Application and runs polling
tests/
└── telegram_bot/
    ├── test_api_client.py       # MockTransport tests for /predict, 503, 422, connection error
    ├── test_formatter.py        # Formatting tests for Legitimate, Spam, Scam replies
    └── test_handlers.py         # Handler tests with fake Update/Context objects
```

## Code Style
- Same as `ml-pipeline` and `prediction-api`: type-annotated functions, concise docstrings, pure formatting/client logic separated from `python-telegram-bot` handler wiring.
- Async handlers (`async def`) using `httpx.AsyncClient` so the bot never blocks while waiting on `prediction-api`.

Example reply format:
```text
🚨 Scam (97.3% confidence)

Why: Contains a link/URL; Uses urgency or account-verification language | key terms: verify, url, locked, pin, bank
```

## Testing Strategy
- **Framework:** `pytest`
- **Locations:** `tests/telegram_bot/`
- **Levels:**
  - **API client tests (`test_api_client.py`):** Use `httpx.MockTransport` to verify `200` parsing, `503` (model not loaded), `422` (validation error), and network/timeout error handling without starting a real server.
  - **Formatter tests (`test_formatter.py`):** Verify output formatting for `Legitimate`, `Spam`, and `Scam` responses (label, confidence %, explanation summary).
  - **Handler tests (`test_handlers.py`):** Test `/start`, `/help`, text/forwarded messages, empty/media-only messages, and API error replies using lightweight fake `Update`/`Context` objects (no real Telegram token or network needed).

## Boundaries
- **Always:**
  - Load `TELEGRAM_BOT_TOKEN` from environment / `.env` (never hardcode).
  - Keep `.env.example` updated if new env vars are added.
  - Run `pytest` and `ruff check` before marking tasks done.
- **Ask first:**
  - Adding group-chat auto-moderation, message-deletion permissions, or database logging.
  - Adding webhook/Docker deployment setup.
- **Never:**
  - Commit `.env` or any real `TELEGRAM_BOT_TOKEN`.
  - Log full user message text in stdout/files (user privacy).
  - Import `ml_pipeline` or load `.joblib` files directly inside `telegram_bot` (always go through `prediction-api`).

## Success Criteria
- `uv run python -m src.telegram_bot.main` starts cleanly with long polling when `TELEGRAM_BOT_TOKEN` is set, and exits with a clear message if the token is missing.
- Forwarding or sending a text message returns the classification (`Legitimate`, `Spam`, or `Scam`), confidence %, and explanation from `prediction-api`.
- API downtime or `503` returns a friendly error message to the user without crashing the bot.
- `uv run pytest tests/telegram_bot -v` passes with 0 failures and `uv run ruff check src/telegram_bot tests/telegram_bot` is clean.

## Out of Scope (Deferred)
- **Group chat auto-moderation / auto-delete:** Deferred to V2; V1 is 1-on-1 message checking.
- **Image/OCR scanning & Khmer language support:** Deferred to V2.
- **24/7 cloud hosting / webhooks:** Deferred to V2; V1 uses local long polling.

## Open Questions
None — ready for your approval before I plan and implement `telegram-bot`.
