# Mobile API Guide (Android/iOS)

Base URL:
- Local: `http://localhost:8000`
- Android emulator: `http://10.0.2.2:8000`

## Recommended Endpoints (v1)

- `GET /api/mobile/v1/health`
- `POST /api/mobile/v1/predictions`
  - multipart form field: `file`
  - query: `save_to_history=true|false`
- `POST /api/mobile/v1/predictions/base64`
- `POST /api/mobile/v1/images/validate`
  - multipart form field: `file`
  - returns `is_food=true|false` and message for non-food uploads
- `GET /api/mobile/v1/predictions/history?limit=20&offset=0`
- `DELETE /api/mobile/v1/predictions/history/{prediction_id}`
- `GET /api/mobile/v1/stats`
- `GET /api/mobile/v1/foods`
- `GET /api/mobile/v1/foods/search?query=...`

## Example: multipart prediction

```bash
curl -X POST "http://localhost:8000/api/mobile/v1/predictions" \
  -F "file=@pizza.jpg"
```

## Example: base64 prediction

```json
POST /api/mobile/v1/predictions/base64
{
  "image_base64": "<base64-image>",
  "filename": "capture.jpg",
  "save_to_history": true
}
```

## Example: validate before prediction (recommended)

```bash
curl -X POST "http://localhost:8000/api/mobile/v1/images/validate" \
  -F "file=@photo.jpg"
```

Response fields:
- `is_food`: whether the image looks food-related
- `confidence`: top prediction confidence (0-100)
- `message`: non-empty when image is not food

If you call prediction endpoints with non-food images, the API returns `400` with:
- `detail`: `Image does not look food-related. Please upload a food image.`

## Legacy Compatibility

Older routes under `/api/mobile/*` are still available:
- `/api/mobile/predict`
- `/api/mobile/history`
- `/api/mobile/stats`
- `/api/mobile/delete/{prediction_id}`
- `/api/mobile/foods`
- `/api/mobile/search`

Use `/api/mobile/v1/*` for all new mobile clients.
