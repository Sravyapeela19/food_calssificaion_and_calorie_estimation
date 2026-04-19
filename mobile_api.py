"""
Mobile API endpoints for Food Recognition.
Designed for Android/iOS clients with a versioned contract and legacy compatibility routes.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from PIL import Image

logger = logging.getLogger(__name__)
FOOD_MIN_CONFIDENCE = float(os.getenv("FOOD_MIN_CONFIDENCE", "0.65"))


# Router mounted by app.py
mobile_router = APIRouter(prefix="/api/mobile", tags=["Mobile"])


# Dependencies injected by app startup
food_model = None
calorie_estimator = None
db_manager = None


# ---------- Response Models ----------
class NutritionalInfo(BaseModel):
    protein: str
    carbs: str
    fat: str
    fiber: str
    sugar: str


class AlternativePrediction(BaseModel):
    food_name: str
    confidence: float


class MobilePredictionResponse(BaseModel):
    success: bool = True
    food_name: str
    confidence: float = Field(..., description="Confidence percentage (0-100)")
    calories: int
    serving_size: str
    nutritional_info: NutritionalInfo
    alternatives: List[AlternativePrediction]
    prediction_id: Optional[int] = None
    prediction_source: str
    warning: Optional[str] = None


class HistoryItem(BaseModel):
    id: int
    food_name: str
    confidence: float
    calories: int
    image_name: Optional[str] = None
    timestamp: str


class MobileHistoryResponse(BaseModel):
    success: bool = True
    total_count: int
    limit: int
    offset: int
    items: List[HistoryItem]


class MobileStatsResponse(BaseModel):
    success: bool = True
    total_predictions: int
    today_predictions: int
    today_calories: int
    average_confidence: float
    most_common_food: Optional[str] = None


class DeleteResponse(BaseModel):
    success: bool = True
    message: str


class Base64ImageRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image data")
    filename: Optional[str] = "mobile_image.jpg"
    save_to_history: bool = True


class FoodItem(BaseModel):
    name: str
    calories: int
    serving_size: str
    nutritional_info: NutritionalInfo


class FoodsListResponse(BaseModel):
    success: bool = True
    total_foods: int
    foods: List[FoodItem]


class FoodsSearchResponse(BaseModel):
    success: bool = True
    query: str
    results_count: int
    results: List[FoodItem]


class ImageValidationResponse(BaseModel):
    success: bool = True
    is_food: bool
    confidence: float = Field(..., description="Top prediction confidence percentage (0-100)")
    food_name: str
    source: str
    message: Optional[str] = None


def init_mobile_router(model, estimator, db):
    """Initialize mobile router dependencies from app startup."""
    global food_model, calorie_estimator, db_manager
    food_model = model
    calorie_estimator = estimator
    db_manager = db


def _ensure_dependencies_ready() -> None:
    if food_model is None or calorie_estimator is None or db_manager is None:
        raise HTTPException(
            status_code=503,
            detail="Mobile API is not initialized yet. Try again in a few seconds.",
        )


def _load_pil_image(image_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}") from exc


def _nutrition_model_from_dict(nutrition: Dict[str, Any]) -> NutritionalInfo:
    return NutritionalInfo(
        protein=str(nutrition.get("protein", "0g")),
        carbs=str(nutrition.get("carbs", "0g")),
        fat=str(nutrition.get("fat", "0g")),
        fiber=str(nutrition.get("fiber", "0g")),
        sugar=str(nutrition.get("sugar", "0g")),
    )


def _normalize_prediction_confidence(value: Any) -> float:
    confidence = float(value or 0.0)
    if confidence > 1.0:
        confidence = confidence / 100.0
    if confidence < 0.0:
        return 0.0
    if confidence > 1.0:
        return 1.0
    return confidence


def _assess_food_prediction(prediction_result: Dict[str, Any]) -> Dict[str, Any]:
    food_name = str(prediction_result.get("food_name", "")).strip()
    source = str(prediction_result.get("source", "unknown"))
    base_confidence = _normalize_prediction_confidence(prediction_result.get("confidence"))

    top_confidence = base_confidence
    top_predictions = prediction_result.get("top_predictions", [])
    if isinstance(top_predictions, list) and top_predictions:
        top_confidence = _normalize_prediction_confidence(top_predictions[0].get("confidence"))

    is_food = bool(food_name) and top_confidence >= FOOD_MIN_CONFIDENCE
    message = None
    if not is_food:
        message = "Image does not look food-related. Please upload a food image."

    return {
        "is_food": is_food,
        "confidence": round(top_confidence * 100, 2),
        "food_name": food_name,
        "source": source,
        "message": message,
    }


def _validate_food_prediction(prediction_result: Dict[str, Any]) -> None:
    assessment = _assess_food_prediction(prediction_result)
    if assessment["is_food"]:
        return

    # Keep 400 to align with web behavior and MAUI error handling.
    raise HTTPException(status_code=400, detail=assessment["message"])


def _build_prediction_response(
    *, image: Image.Image, image_name: Optional[str], save_to_history: bool
) -> MobilePredictionResponse:
    _ensure_dependencies_ready()

    prediction_result = food_model.predict(image)
    _validate_food_prediction(prediction_result)

    calorie_info = calorie_estimator.estimate(
        food_name=prediction_result["food_name"],
        confidence=prediction_result["confidence"],
    )

    alternatives = [
        AlternativePrediction(
            food_name=str(pred.get("food_name", "Unknown")),
            confidence=round(float(pred.get("confidence", 0.0)) * 100, 2),
        )
        for pred in prediction_result.get("top_predictions", [])[1:6]
    ]

    prediction_id: Optional[int] = None
    if save_to_history:
        prediction_id = db_manager.save_prediction(
            food_name=prediction_result["food_name"],
            confidence=round(float(prediction_result["confidence"]) * 100, 2),
            calories=int(calorie_info["calories"]),
            image_name=image_name,
        )

    response = MobilePredictionResponse(
        food_name=prediction_result["food_name"],
        confidence=round(float(prediction_result["confidence"]) * 100, 2),
        calories=int(calorie_info["calories"]),
        serving_size=str(calorie_info["serving_size"]),
        nutritional_info=_nutrition_model_from_dict(calorie_info.get("nutritional_info", {})),
        alternatives=alternatives,
        prediction_id=prediction_id,
        prediction_source=str(prediction_result.get("source", "unknown")),
        warning=prediction_result.get("warning"),
    )

    logger.info("Mobile prediction: %s (%.2f%%)", response.food_name, response.confidence)
    return response


def _get_food_item(food_name: str) -> FoodItem:
    info = calorie_estimator.estimate(food_name, confidence=1.0)
    return FoodItem(
        name=food_name,
        calories=int(info["calories"]),
        serving_size=str(info["serving_size"]),
        nutritional_info=_nutrition_model_from_dict(info.get("nutritional_info", {})),
    )


# ---------- Versioned Mobile API (recommended) ----------
@mobile_router.get("/v1/health")
async def mobile_health_check_v1():
    _ensure_dependencies_ready()
    return {
        "success": True,
        "status": "online",
        "version": "v1",
        "recommended_endpoints": {
            "predict_multipart": "/api/mobile/v1/predictions",
            "predict_base64": "/api/mobile/v1/predictions/base64",
            "validate_image": "/api/mobile/v1/images/validate",
            "history": "/api/mobile/v1/predictions/history",
            "stats": "/api/mobile/v1/stats",
            "foods": "/api/mobile/v1/foods",
        },
    }


@mobile_router.post("/v1/images/validate", response_model=ImageValidationResponse)
async def mobile_validate_image_v1(file: UploadFile = File(...)):
    _ensure_dependencies_ready()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    image = _load_pil_image(contents)
    prediction_result = food_model.predict(image)
    assessment = _assess_food_prediction(prediction_result)
    return ImageValidationResponse(**assessment)


@mobile_router.post("/v1/predictions", response_model=MobilePredictionResponse)
async def mobile_predict_food_v1(
    file: UploadFile = File(...),
    save_to_history: bool = Query(True, description="Save prediction to history"),
):
    _ensure_dependencies_ready()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    image = _load_pil_image(contents)
    return _build_prediction_response(
        image=image,
        image_name=file.filename,
        save_to_history=save_to_history,
    )


@mobile_router.post("/v1/predictions/base64", response_model=MobilePredictionResponse)
async def mobile_predict_food_base64_v1(payload: Base64ImageRequest):
    _ensure_dependencies_ready()

    try:
        raw = payload.image_base64.strip()
        if "," in raw:
            raw = raw.split(",", 1)[1]
        image_bytes = base64.b64decode(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc

    image = _load_pil_image(image_bytes)
    return _build_prediction_response(
        image=image,
        image_name=payload.filename,
        save_to_history=payload.save_to_history,
    )


@mobile_router.get("/v1/predictions/history", response_model=MobileHistoryResponse)
async def mobile_get_history_v1(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    _ensure_dependencies_ready()

    # Database currently supports only LIMIT, so we over-fetch and then slice.
    raw_history = db_manager.get_history(limit=limit + offset)
    sliced = raw_history[offset : offset + limit]

    items = [
        HistoryItem(
            id=int(item["id"]),
            food_name=str(item["food_name"]),
            confidence=float(item["confidence"]),
            calories=int(item["calories"]),
            image_name=item.get("image_name"),
            timestamp=str(item.get("created_at", "")),
        )
        for item in sliced
    ]

    return MobileHistoryResponse(
        total_count=len(items),
        limit=limit,
        offset=offset,
        items=items,
    )


@mobile_router.delete("/v1/predictions/history/{prediction_id}", response_model=DeleteResponse)
async def mobile_delete_prediction_v1(prediction_id: int):
    _ensure_dependencies_ready()
    db_manager.delete_prediction(prediction_id)
    return DeleteResponse(message=f"Prediction {prediction_id} deleted successfully")


@mobile_router.get("/v1/stats", response_model=MobileStatsResponse)
async def mobile_get_stats_v1():
    _ensure_dependencies_ready()
    stats = db_manager.get_statistics()

    most_common = None
    if stats.get("top_foods"):
        most_common = stats["top_foods"][0].get("food_name")

    return MobileStatsResponse(
        total_predictions=int(stats.get("total_predictions", 0)),
        today_predictions=int(stats.get("today_predictions", 0)),
        today_calories=int(stats.get("today_calories", 0)),
        average_confidence=float(stats.get("average_confidence", 0.0)),
        most_common_food=most_common,
    )


@mobile_router.get("/v1/foods", response_model=FoodsListResponse)
async def mobile_get_available_foods_v1():
    _ensure_dependencies_ready()
    foods = sorted(calorie_estimator.get_all_foods())
    results = [_get_food_item(name) for name in foods]
    return FoodsListResponse(total_foods=len(results), foods=results)


@mobile_router.get("/v1/foods/search", response_model=FoodsSearchResponse)
async def mobile_search_food_v1(query: str = Query(..., min_length=1, max_length=64)):
    _ensure_dependencies_ready()
    q = query.strip().lower()
    if hasattr(calorie_estimator, "search_foods"):
        foods = calorie_estimator.search_foods(q, limit=25)
    else:
        foods = sorted(
            [name for name in calorie_estimator.get_all_foods() if q in name.lower()]
        )
    results = [_get_food_item(name) for name in foods]
    return FoodsSearchResponse(query=query, results_count=len(results), results=results)


# ---------- Legacy Compatibility Routes ----------
# These keep existing mobile clients working while new clients should use /v1/*.


@mobile_router.get("/health")
async def mobile_health_check_legacy():
    return await mobile_health_check_v1()


@mobile_router.post("/validate", response_model=ImageValidationResponse)
async def mobile_validate_image_legacy(file: UploadFile = File(...)):
    return await mobile_validate_image_v1(file=file)


@mobile_router.post("/predict", response_model=MobilePredictionResponse)
async def mobile_predict_food_legacy(
    file: UploadFile = File(...),
    save_to_history: bool = Query(True),
):
    return await mobile_predict_food_v1(file=file, save_to_history=save_to_history)


@mobile_router.get("/history", response_model=MobileHistoryResponse)
async def mobile_get_history_legacy(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    return await mobile_get_history_v1(limit=limit, offset=offset)


@mobile_router.get("/stats", response_model=MobileStatsResponse)
async def mobile_get_stats_legacy():
    return await mobile_get_stats_v1()


@mobile_router.delete("/delete/{prediction_id}", response_model=DeleteResponse)
async def mobile_delete_prediction_legacy(prediction_id: int):
    return await mobile_delete_prediction_v1(prediction_id=prediction_id)


@mobile_router.get("/foods", response_model=FoodsListResponse)
async def mobile_get_available_foods_legacy():
    return await mobile_get_available_foods_v1()


@mobile_router.get("/search", response_model=FoodsSearchResponse)
async def mobile_search_food_legacy(query: str = Query(..., min_length=1, max_length=64)):
    return await mobile_search_food_v1(query=query)
