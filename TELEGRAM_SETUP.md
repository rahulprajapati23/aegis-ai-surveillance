# Telegram Alert Setup Guide

This guide explains how to connect your AI Security Camera to Telegram for real-time intrusion alerts.

---

## Overview

When an intrusion occurs and evidence is saved, the system can automatically send:

- A formatted security alert message
- The captured evidence image
- Track ID, threat level, confidence, time, and detected objects

---

## Step 1 — Create a Telegram Bot

1. Open Telegram and search for **@BotFather**
2. Start a chat and send: `/newbot`
3. Follow the prompts to choose a bot name and username
4. BotFather will reply with your **bot token**, for example:

```text
123456789:AAHxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

5. Copy and save this token securely

---

## Step 2 — Get Your Chat ID

### Option A — Personal chat (alerts to yourself)

1. Search for your new bot in Telegram and press **Start**
2. Send any message to the bot (for example: `hello`)
3. Open this URL in your browser (replace `YOUR_BOT_TOKEN`):

```text
https://api.telegram.org/botYOUR_BOT_TOKEN/getUpdates
```

4. Find `"chat":{"id":` in the JSON response
5. Copy the number — this is your **chat_id**

Example:

```json
"chat": {"id": 987654321, "first_name": "YourName", "type": "private"}
```

Chat ID = `987654321`

### Option B — Group chat

1. Add your bot to a Telegram group
2. Send a message in the group
3. Open the same `getUpdates` URL
4. Use the group chat ID (often a negative number, e.g. `-1001234567890`)

---

## Step 3 — Configure config.json

Open `config.json` and set:

```json
{
  "camera_name": "Main Gate",
  "telegram_enabled": true,
  "telegram_bot_token": "123456789:AAHxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
  "telegram_chat_id": "987654321"
}
```

| Field | Description |
|-------|-------------|
| `camera_name` | Shown in alert message (e.g. Main Gate, Warehouse Cam 1) |
| `telegram_enabled` | Set `true` to enable alerts |
| `telegram_bot_token` | Token from BotFather |
| `telegram_chat_id` | Your chat or group ID |

### Optional settings

```json
{
  "telegram_retry_attempts": 3,
  "telegram_retry_delay_seconds": 2.0,
  "alert_log_path": "evidence/alerts.log",
  "alert_notification_seconds": 2.5
}
```

---

## Step 4 — Run the Application

```bash
python main.py
```

Or on Windows:

```bash
run.bat
```

---

## Step 5 — Test an Alert

1. Start the application with Telegram enabled
2. Walk into the restricted zone until intrusion triggers
3. You should see on screen:
   - `EVIDENCE CAPTURED`
   - `ALERT SENT` (after Telegram confirms delivery)
4. Check your Telegram chat for the alert and image

---

## Example Alert Message

```text
🚨 SECURITY ALERT

Camera: Main Gate

Track ID: 5

Threat Level: LOW

Confidence: 94%

Time:
2026-06-18 08:45:22

Objects:
Backpack, Phone

Evidence image attached below.
```

The evidence `.jpg` image is attached below the caption.

---

## Troubleshooting

### No alert received

- Confirm `telegram_enabled` is `true`
- Verify bot token and chat ID are correct (no extra spaces)
- Send `/start` to your bot before testing
- Check `evidence/alerts.log` for error messages

### `Unauthorized` error

- Bot token is invalid — create a new token with BotFather using `/token`

### `Bad Request: chat not found`

- Chat ID is wrong — re-check with `getUpdates`
- For groups, make sure the bot is still in the group

### `Bad Request: chat_id is empty`

- `telegram_chat_id` is blank in `config.json`

### Alert sent but no image

- Evidence capture may have failed — check `evidence/evidence.log`
- Ensure `enable_evidence_capture` is `true`

### Internet connection required

- Telegram API needs an active internet connection
- The camera loop continues even if Telegram fails

---

## Security Notes

- **Never share your bot token publicly**
- Do not commit `config.json` with real tokens to public repositories
- Consider using environment variables for production deployments
- Revoke and regenerate the token via BotFather if leaked

---

## Verify Database Records

After a successful alert:

```bash
sqlite3 evidence/events.db "SELECT event_id, track_id, alert_sent, alert_timestamp FROM events;"
```

Expected:

| event_id | track_id | alert_sent | alert_timestamp |
|----------|----------|------------|-----------------|
| 1 | 5 | 1 | 2026-06-18 08:45:25 |

---

## Disable Telegram Alerts

Set in `config.json`:

```json
"telegram_enabled": false
```

The system continues monitoring and saving evidence without sending alerts.
