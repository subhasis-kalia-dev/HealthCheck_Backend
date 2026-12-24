# NutriVision - Backend

Upload a photo of a food label and get a short AI summary of its ingredients, allergens and additives.

**Live demo:** https://ingredienthealthcheck.netlify.app

> The analysis is written by AI and can be wrong. It is not medical advice. If you have an allergy or a health condition, check the label itself.

This is the FastAPI service. The web page is in [HealthCheck_FrontEnd](https://github.com/subhasis-kalia-dev/HealthCheck_FrontEnd).

## How it works

1. Google Cloud Vision reads the text on the label and identifies what is in the photo.
2. OpenAI (`gpt-4o-mini`) writes a summary of under 200 words.

## API

`POST /` with the photo in a form field named `image_file`:

```bash
curl -F "image_file=@label.jpg" http://localhost:8000/
```

```json
{
  "summary": "...",
  "raw_text_detected": "...",
  "detected_labels": ["Food (Score: 0.95)"]
}
```

Photos can be JPEG, PNG, WebP, GIF or BMP, up to 10 MB. Problems come back as `{"detail": "..."}` with status 411 or 413 (upload size), 415 (not a supported image), 429 (too many requests) or 502 (Google or OpenAI failed).

## Run locally

Needs Python 3, an OpenAI API key and a Google Cloud service account that can use the Vision API.

```bash
git clone https://github.com/subhasis-kalia-dev/HealthCheck_Backend.git
cd HealthCheck_Backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

## Settings

Set these as environment variables or in a `.env` file. Never commit that file.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI key |
| `GOOGLE_APPLICATION_CREDENTIALS_JSON` | Google service account JSON file, base64-encoded |
| `RATE_LIMIT_PER_MINUTE` | Requests per visitor per minute. Default `10` |
| `RATE_LIMIT_PER_DAY` | Total requests per day. Default `200` |
| `FORWARDED_ALLOW_IPS` | Uvicorn setting: proxies trusted to report the visitor's address. Default `127.0.0.1`. Set it as an environment variable, not in `.env` |

If `GOOGLE_APPLICATION_CREDENTIALS_JSON` isn't set, Google's default credentials are used. The server doesn't start without working Google credentials.

Websites allowed to call the API are listed in `origins` in `main.py`.

Request limits are kept in memory per server process and reset on restart. Behind a proxy that isn't trusted, all visitors can share one per-minute limit. Also set spending limits in your OpenAI and Google Cloud accounts.

## Tests

```bash
pip install pytest httpx
pytest
```

## Built with

FastAPI, Google Cloud Vision, OpenAI, Render
