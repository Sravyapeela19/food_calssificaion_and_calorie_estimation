# Food Recognition and Calorie Estimation

FastAPI backend for food recognition, calorie estimation, web UI pages, and mobile APIs.

## Current App Structure

- Web pages (multi-page UI):
  - `GET /analyze` - Upload image and start analysis
  - `GET /result` - View latest analysis result
  - `GET /history` - View saved predictions
  - `GET /stats` - View usage statistics
- API (web/frontend):
  - `GET /health`
  - `POST /api/predict`
  - `GET /api/history?limit=10`
  - `GET /api/stats`
  - `DELETE /api/history/{prediction_id}`
- API (mobile):
  - `GET /api/mobile/v1/health`
  - `POST /api/mobile/v1/predictions` (multipart image)
  - `POST /api/mobile/v1/predictions/base64`
  - `GET /api/mobile/v1/predictions/history?limit=20&offset=0`
  - `GET /api/mobile/v1/stats`
  - `GET /api/mobile/v1/foods`
  - `GET /api/mobile/v1/foods/search?query=pizza`

Legacy mobile routes under `/api/mobile/*` remain available for compatibility.

## Model Behavior

- Primary local model path: `models/food_model_trained.h5`
- Legacy fallback path: `models/food_model.h5`
- Clarifai is used when `CLARIFAI_API_KEY` is configured.
- If Clarifai fails, response source is explicitly marked as fallback.

## Run Locally

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure environment:

```bash
cp .env.example .env
# set CLARIFAI_API_KEY in .env
# optional: set USDA_FDC_API_KEY for higher-quality nutrition lookups
```

Nutrition lookup is now real-time:

- Primary provider: USDA FoodData Central (when `USDA_FDC_API_KEY` is set)
- Fallback provider: OpenFoodFacts public API
- Local JSON nutrition lookup is no longer used by the estimator path

3. Start server:

```bash
python app.py
```

4. Open web UI:

- `http://localhost:8000/analyze`

## Windows Troubleshooting

If `http://localhost:8000/` does not open on Windows, the problem is usually that the API is not running or port `8000` is unavailable.

Quick checks:

1. Start the app from the project folder:

```bash
python app.py
```

2. Confirm startup logs show the server listening on `0.0.0.0:8000`.

3. Check whether another process is already using port `8000`:

```powershell
netstat -ano | findstr :8000
```

4. Try `http://127.0.0.1:8000/analyze` if `localhost` is not resolving as expected.

5. If startup fails, verify dependencies are installed:

```bash
pip install -r requirements.txt
```

## Project Layout

```text
food_calssificaion_calorie_estimation/
├── app.py
├── food_recognition.py
├── calorie_estimator.py
├── database.py
├── mobile_api.py
├── templates/
│   ├── pages/
│   └── errors/
├── static/
│   ├── css/
│   └── js/pages/
├── models/
│   ├── food_model_trained.h5
│   ├── food_model.h5
│   └── class_names.json
└── data/  # optional legacy artifacts
```
