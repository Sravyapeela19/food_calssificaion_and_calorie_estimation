# Project Summary (Current)

## What is implemented

- Multi-page web app served by FastAPI:
  - `/analyze`, `/result`, `/history`, `/stats`
- Structured JSON APIs for web and integrations:
  - `/api/predict`, `/api/history`, `/api/stats`
- Mobile API contract (versioned):
  - `/api/mobile/v1/*` + legacy compatibility routes
- Local model loading with robust fallback:
  - primary `models/food_model_trained.h5`
  - legacy `models/food_model.h5`
- Clarifai integration with explicit fallback warning/source in responses
- SQLite-backed prediction storage and stats

## Error UX

- HTML 404 page
- HTML invalid input page

## Runtime notes

- Start: `python app.py`
- Health: `GET /health`
- Main web entry: `GET /analyze`
