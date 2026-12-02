# Bet tracker on Telegram: the bot, cyber (D143 phase 3)

**Goal:** a member links their Telegram chat to their Spix account once, and the SpixTracker bot then delivers the
bet tracker's messages: one live message per bet edited in place, and a ping for each decision. The bot answers
/start, /bets, /settings, /pause, /resume, /unlink and /help.

**Spec:** the plan "Bet tracker on Telegram" (1 Dec 2026, https://claude.ai/artifact/KTVRQbk6N1ZJ3vcS8nDfz4),
sections 6, 8 and 9 (phase 3). The backend half (the rules, `Index/bet_tracker.db`, the outbox, the tracker job,
`/api/bets`) is on main at 662e25e: `docs/superpowers/plans/2026-12-02-bet-tracker-backend.md`.

**Owner's decisions** (2 Dec): the bot is SpixTracker (`@SpixTrackerBot` or similar, made with BotFather by the
owner); decisions only by default; a free account tracks 1 bet at a time and a paid one any number (`/api/bets`
enforces it); the owner alone on the Mac until the server move.

## Global constraints

- Nothing live changes. `SPIX_TELEGRAM_BOT` (off by default) gates the link routes (404 when off) and the bot job
  (exits at once when off). No launchd install, no website restart, no message sent to Telegram while building.
- The token is `SPIX_TELEGRAM_BOT_TOKEN` in `.env`, added by the owner. It is never printed, logged or stored, and
  any error text that could hold it (a Telegram URL contains it) is redacted. Errors are logged by type only.
- Chat ids, hashed link codes and live-message ids live in their own file, `Index/telegram_bot.db` (WAL;
  `SPIX_TELEGRAM_BOT_DB` overrides it; tests use a temporary file through conftest). Never committed.
- The outbox is read only through `bet_tracker_store.Store` (`pending_messages`, `mark_sent`, `mark_failed`,
  `start_delivery`, `stop_delivery`, settings and bets). No second outbox, no direct reads of its tables.
- The bot's own texts follow the plan's never list: no prices, no odds, no bookmaker links, no other bet, no
  "unlucky". /help carries 18+ and GamCare 0808 8020 133.
- Group chats are refused. An unlinked chat gets one line pointing to the website.

## Tasks

| # | Task | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | Link store: `Index/telegram_bot.db`, one-time codes (hashed, 10 minutes, single use), links, live-message ids | Done | f60300f.. | 10 passed |
| 2 | Website routes `/api/telegram` (status, new link, unlink) behind `SPIX_TELEGRAM_BOT`, mounted in `api.py` | Done | 210d6ca.. | 6 passed |
| 3 | Telegram client: the Bot API calls the bot needs, errors sorted into short kinds, the token never in any text | Done | c4dabd3.. | 7 passed |
| 4 | Commands and buttons: /start with a code, /bets, /settings, /pause, /resume, /unlink, /help, mute | Done | f0efd2a.. | 15 passed |
| 5 | Sender: the outbox to chats, live-message edits, pacing under Telegram's limits, blocked bot handling | Done | cd66a9b.. | 13 passed |
| 6 | The bot job: long polling loop, `--once`, `--check`, off switch; no launchd install | Done | c053b32.. | 8 passed |

### 1. Link store (`Scripts/web_app/telegram_links.py`)
- Tables `links` (account id, chat id, linked at; one chat per account and one account per chat), `link_codes`
  (SHA-256 of the code, account id, created, expires, used), `live_messages` (account id, bet id, chat id, Telegram
  message id), `bot_state` (the update offset).
- `new_code(user_id)`: a random code fit for a `t.me/<bot>?start=` link, valid 10 minutes, once. A new code
  cancels the account's earlier unused ones; at most 5 codes an hour per account.
- `redeem(code, chat_id)`: linked, or why not (unknown, expired, used, chat linked to another account). Linking an
  account again from a new chat moves the link.
- `unlink_user`, `chat_for`, `user_for`, live-message get, set and forget.

### 2. Routes (`Scripts/web_app/routers/telegram.py`)
- `GET /api/telegram`: linked or not, since when, the bot's name.
- `POST /api/telegram/link`: a fresh deep link and how long it lasts, with the privacy line.
- `DELETE /api/telegram/link`: unlinks, and tells the tracker to stop delivery.
- Signed-in members only; 404 while the switch is off. The bot's username is `SPIX_TELEGRAM_BOT_USERNAME`
  (default `SpixTrackerBot`), which is not a secret.

### 3. Client (`Scripts/web_app/telegram_bot/client.py`)
- `get_updates`, `send_message`, `edit_message`, `answer_callback`, `get_me` over httpx.
- `TelegramError.kind`: `blocked`, `chat_gone`, `rate_limited` (with Telegram's wait), `not_modified`,
  `message_gone`, `bad_request`, `server`, `network`. The message never carries the URL or the token.

### 4. Commands (`Scripts/web_app/telegram_bot/commands.py`)
- /start with a code links the chat and starts delivery; /start alone, or any text from an unlinked chat, gets the
  one line pointing to the website.
- /bets: each tracked bet and its legs, with a mute button. /settings: decisions only or every update, quiet hours
  (buttons). /pause (2 hours, until 08:00 tomorrow, until resumed) and /resume. /unlink deletes the link and stops
  delivery. /help: what the bot does, Spix's card count, the privacy line, 18+, GamCare.
- A button only acts on the pressing chat's own account and bets.

### 5. Sender (`Scripts/web_app/telegram_bot/sender.py`)
- A ping is a new message with sound. A live row edits the bet's live message silently, or sends it silently the
  first time; an edit that changes nothing counts as sent; a live message that is gone is sent again.
- No link for the account: `mark_failed(id, "not_linked")`. Blocked bot or deleted chat: the link is removed,
  `stop_delivery`, `mark_failed(id, "blocked")`. Rate limited, network or server trouble: the message stays queued
  and the round stops. A message Telegram refuses: `mark_failed(id, "bad_request")`.
- Pacing: at least 1.1 s between messages to one chat and at most 20 a second overall.

### 6. Job (`Scripts/web_app/telegram_bot/__main__.py`)
- `PYTHONPATH=Scripts .venv/bin/python -m web_app.telegram_bot [--once] [--check]`. Off switch: exits 0 at once.
  No token: exits 2 and names the missing setting, never a value.
- A loop of a short long-poll for commands, then one sending round; backs off after errors.
- `--check` asks Telegram for the bot's name (one call, for the owner to run once the token is in `.env`).
- No launchd file is installed. The orchestrator adds one when the owner says so.
