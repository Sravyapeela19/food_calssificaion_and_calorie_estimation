# Why Predictions Can Be Wrong

## Main reasons

- Model has not seen similar food images during training
- Image quality is poor (angle, lighting, blur)
- Food is partially visible or mixed with other items

## How the app currently behaves

- Tries Clarifai first (if configured)
- Falls back to local model when external API is unavailable
- Returns source and warning metadata so fallback is visible

## Fast checks

1. Verify `prediction_source` in API response
2. If fallback is active, check `warning`
3. Confirm `CLARIFAI_API_KEY` in `.env`
4. Confirm trained model exists at `models/food_model_trained.h5`

## Best fix path

1. Keep Clarifai enabled for robust baseline
2. Train/improve local model and deploy to `models/food_model_trained.h5`
3. Use better input photos (single food object, good lighting)
