# Model Accuracy Guide

## Current inference sources

1. Clarifai (preferred when `CLARIFAI_API_KEY` is configured)
2. Local model fallback (`models/food_model_trained.h5`)

If Clarifai fails, API responses include:
- `prediction_source: local_model_fallback`
- `warning: ...`

## Common causes of low accuracy

- Using an untrained or incompatible model file
- Poor image quality (low light, blur, occlusion)
- Domain mismatch between training images and user photos

## Recommended model files

- Primary: `models/food_model_trained.h5`
- Legacy fallback: `models/food_model.h5`

## Improve local model quality

- Train with Food-101 or custom food dataset
- Use balanced classes and clean labels
- Validate with held-out test data
- Retrain periodically with new feedback samples
