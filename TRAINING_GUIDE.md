# Training Guide

Train and deploy a better local model for this project.

## Output files expected by app

- `models/food_model_trained.h5`
- `models/class_names.json`

## Recommended workflow

1. Train in Colab (GPU)
   - Use `train_food_model.py` or `train_food_model_complete.py`
2. Download artifacts:
   - `food_model_trained.h5`
   - `class_names.json`
3. Copy into this repository:

```bash
cp food_model_trained.h5 models/food_model_trained.h5
cp class_names.json models/class_names.json
```

4. Restart API:

```bash
python app.py
```

## Verify model load

Look for startup logs indicating model loaded from:
- `models/food_model_trained.h5`

If load fails, app may fall back to legacy model or create a new model.
