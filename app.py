from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
import uvicorn
from pathlib import Path
from PIL import Image
import io
import logging
import os

from database import DatabaseManager
from food_recognition import FoodRecognitionModel
from calorie_estimator import CalorieEstimator
from mobile_api import mobile_router, init_mobile_router

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
FOOD_MIN_CONFIDENCE = float(os.getenv("FOOD_MIN_CONFIDENCE", "0.65"))

# Initialize FastAPI app
app = FastAPI(
    title="Food Recognition and Calorie Estimation API",
    description="AI-powered food recognition and calorie estimation service",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend assets
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

# Initialize components
db_manager = DatabaseManager()
food_model = FoodRecognitionModel()
calorie_estimator = CalorieEstimator()

# Include mobile API routes
app.include_router(mobile_router)


@app.on_event("startup")
async def startup_event():
    """Initialize database and models on startup"""
    logger.info("Starting Food Recognition API...")
    db_manager.create_tables()
    food_model.load_model()
    
    # Initialize mobile API router
    init_mobile_router(food_model, calorie_estimator, db_manager)
    
    logger.info("API ready!")


def _wants_html(request: Request) -> bool:
    return "text/html" in request.headers.get("accept", "")


def _normalize_prediction_confidence(value) -> float:
    """Normalize confidence values to 0..1 range."""
    confidence = float(value or 0.0)
    if confidence > 1.0:
        confidence = confidence / 100.0
    if confidence < 0.0:
        return 0.0
    if confidence > 1.0:
        return 1.0
    return confidence


def _assess_food_prediction(prediction_result: dict) -> dict:
    """Assess whether prediction is likely food-related using confidence threshold."""
    food_name = str(prediction_result.get("food_name", "")).strip()
    source = str(prediction_result.get("source", "unknown"))
    base_confidence = _normalize_prediction_confidence(prediction_result.get("confidence"))

    top_confidence = base_confidence
    top_predictions = prediction_result.get("top_predictions", [])
    if isinstance(top_predictions, list) and top_predictions:
        top_confidence = _normalize_prediction_confidence(top_predictions[0].get("confidence"))

    is_food = bool(food_name) and top_confidence >= FOOD_MIN_CONFIDENCE
    message = ""
    if not is_food:
        message = "Image does not look food-related. Please upload a food image."

    return {
        "is_food": is_food,
        "confidence": round(top_confidence * 100, 2),
        "food_name": food_name,
        "source": source,
        "message": message,
    }


@app.exception_handler(404)
async def not_found_handler(request: Request, exc):
    if _wants_html(request):
        return FileResponse(BASE_DIR / "templates" / "errors" / "404.html", status_code=404)
    return JSONResponse(status_code=404, content={"detail": "Not found"})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    if _wants_html(request):
        return FileResponse(BASE_DIR / "templates" / "errors" / "invalid_input.html", status_code=422)
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/analyze", status_code=302)


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "message": "Food Recognition and Calorie Estimation API",
        "status": "active",
        "version": "1.0.0"
    }


@app.get("/.well-known/appspecific/com.chrome.devtools.json", include_in_schema=False)
async def chrome_devtools_probe():
    """Compatibility endpoint to silence harmless browser probe 404s."""
    return JSONResponse(status_code=204, content=None)


@app.get("/analyze", include_in_schema=False)
async def analyze_page():
    """Page 1 - image input and analysis trigger"""
    return FileResponse(BASE_DIR / "templates" / "pages" / "analyze.html")


@app.get("/result", include_in_schema=False)
async def result_page():
    """Page 2 - analysis results"""
    return FileResponse(BASE_DIR / "templates" / "pages" / "result.html")


@app.get("/history", include_in_schema=False)
async def history_page():
    """Prediction history page"""
    return FileResponse(BASE_DIR / "templates" / "pages" / "history.html")


@app.get("/stats", include_in_schema=False)
async def stats_page():
    """Statistics page"""
    return FileResponse(BASE_DIR / "templates" / "pages" / "stats.html")


@app.get("/errors/invalid-input", include_in_schema=False)
async def invalid_input_page():
    """Invalid input error page"""
    return FileResponse(BASE_DIR / "templates" / "errors" / "invalid_input.html")


@app.get("/multi-page", include_in_schema=False)
async def legacy_multi_page_root():
    """Legacy route compatibility"""
    return RedirectResponse(url="/analyze", status_code=302)


@app.get("/multi-page/analyze", include_in_schema=False)
async def legacy_multi_page_analyze():
    """Legacy route compatibility"""
    return RedirectResponse(url="/analyze", status_code=302)


@app.get("/multi-page/result", include_in_schema=False)
async def legacy_multi_page_result():
    """Legacy route compatibility"""
    return RedirectResponse(url="/result", status_code=302)


@app.get("/multi-page/history", include_in_schema=False)
async def legacy_multi_page_history():
    """Legacy route compatibility"""
    return RedirectResponse(url="/history", status_code=302)


@app.get("/multi-page/stats", include_in_schema=False)
async def legacy_multi_page_stats():
    """Legacy route compatibility"""
    return RedirectResponse(url="/stats", status_code=302)


@app.post("/api/validate-image")
async def validate_image(file: UploadFile = File(...)):
    """Validate whether an uploaded image appears to be food-related."""
    try:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")

        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        if image.mode != "RGB":
            image = image.convert("RGB")

        prediction_result = food_model.predict(image)
        assessment = _assess_food_prediction(prediction_result)
        return JSONResponse(content={"success": True, **assessment})
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error validating image: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error validating image: {str(e)}")


@app.post("/api/predict")
@app.post("/predict", include_in_schema=False)
async def predict_food(file: UploadFile = File(...)):
    """
    Predict food type and estimate calories from uploaded image
    
    Args:
        file: Uploaded image file
        
    Returns:
        JSON response with food prediction and calorie estimation
    """
    try:
        def normalize_nutrition_payload(nutrition):
            defaults = {
                "protein": "N/A",
                "carbs": "N/A",
                "fat": "N/A",
                "fiber": "N/A",
                "sugar": "N/A",
            }
            if not isinstance(nutrition, dict):
                return defaults

            normalized = {}
            for key, default_value in defaults.items():
                value = nutrition.get(key)
                if value is None or str(value).strip() == "":
                    normalized[key] = default_value
                else:
                    normalized[key] = str(value)
            return normalized

        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Get food prediction
        prediction_result = food_model.predict(image)
        assessment = _assess_food_prediction(prediction_result)
        if not assessment["is_food"]:
            raise HTTPException(status_code=400, detail=assessment["message"])
        
        # Estimate calories
        calorie_info = calorie_estimator.estimate(
            food_name=prediction_result['food_name'],
            confidence=prediction_result['confidence']
        )
        nutritional_info = normalize_nutrition_payload(calorie_info.get('nutritional_info'))
        
        # Combine results
        top_predictions = [
            {
                "food_name": pred.get("food_name"),
                "confidence": round(float(pred.get("confidence", 0.0)) * 100, 2)
            }
            for pred in prediction_result.get('top_predictions', [])
        ]

        result = {
            "success": True,
            "food_name": prediction_result['food_name'],
            "confidence": round(prediction_result['confidence'] * 100, 2),
            "calories": calorie_info['calories'],
            "serving_size": calorie_info['serving_size'],
            "nutritional_info": nutritional_info,
            "top_predictions": top_predictions,
            "prediction_source": prediction_result.get("source", "unknown")
        }

        if prediction_result.get("warning"):
            result["warning"] = prediction_result["warning"]
        
        # Save to database
        db_manager.save_prediction(
            food_name=result['food_name'],
            confidence=result['confidence'],
            calories=result['calories'],
            image_name=file.filename
        )
        
        logger.info(f"Prediction: {result['food_name']} ({result['confidence']}%)")
        
        return JSONResponse(content=result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/api/history")
async def get_history(limit: int = 10):
    """
    Get prediction history
    
    Args:
        limit: Number of records to return
        
    Returns:
        List of past predictions
    """
    try:
        history = db_manager.get_history(limit=limit)
        return {"success": True, "history": history}
    except Exception as e:
        logger.error(f"Error fetching history: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_statistics():
    """
    Get usage statistics
    
    Returns:
        Statistics about predictions
    """
    try:
        stats = db_manager.get_statistics()
        return {"success": True, "statistics": stats}
    except Exception as e:
        logger.error(f"Error fetching statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/history/{prediction_id}")
async def delete_prediction(prediction_id: int):
    """
    Delete a prediction from history
    
    Args:
        prediction_id: ID of prediction to delete
    """
    try:
        db_manager.delete_prediction(prediction_id)
        return {"success": True, "message": "Prediction deleted successfully"}
    except Exception as e:
        logger.error(f"Error deleting prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
