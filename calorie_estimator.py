import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class CalorieEstimator:
    """Estimate calories/macros using real-time nutrition APIs with local caching."""

    DEFAULT_DISCOVERY_FOODS = [
        "Apple",
        "Banana",
        "Orange",
        "Rice",
        "Chicken",
        "Egg",
        "Salad",
        "Bread",
        "Pizza",
        "Sushi",
    ]

    def __init__(
        self,
        fdc_api_key: Optional[str] = None,
        timeout_seconds: int = 6,
        cache_ttl_seconds: int = 1800,
        cache_max_entries: int = 512,
    ):
        self.fdc_api_key = (fdc_api_key or os.getenv("USDA_FDC_API_KEY", "")).strip()
        self.timeout_seconds = float(os.getenv("NUTRITION_API_TIMEOUT_SECONDS", timeout_seconds))
        self.cache_ttl_seconds = int(os.getenv("NUTRITION_CACHE_TTL_SECONDS", cache_ttl_seconds))
        self.cache_max_entries = int(os.getenv("NUTRITION_CACHE_MAX_ENTRIES", cache_max_entries))

        self._cache: Dict[str, Dict] = {}
        self._known_food_names = set()

        provider_label = "USDA+OpenFoodFacts" if self.fdc_api_key else "OpenFoodFacts"
        logger.info("CalorieEstimator initialized with provider=%s", provider_label)

    def estimate(self, food_name: str, confidence: float = 1.0) -> Dict:
        """
        Estimate calories and nutritional information for a food item.

        Returns:
            {
              "calories": int,
              "serving_size": str,
              "nutritional_info": {"protein": "xg", ...},
              "source": str,
              "note": Optional[str]
            }
        """
        normalized_input = self._normalize_food_text(food_name)
        if not normalized_input:
            return self._fallback_estimate(food_name="Unknown", confidence=confidence)

        self._known_food_names.add(normalized_input.title())

        cached = self._get_cached(normalized_input)
        if cached is not None:
            result = dict(cached)
            if result.get("source") != "fallback_estimate":
                result["source"] = f"cache:{result['source']}"
            return result

        result = None
        if self.fdc_api_key:
            result = self._fetch_from_usda_fdc(normalized_input)

        if result is None:
            result = self._fetch_from_openfoodfacts(normalized_input)

        if result is None:
            result = self._fallback_estimate(food_name=normalized_input.title(), confidence=confidence)

        self._set_cached(normalized_input, result)
        return result

    def get_all_foods(self) -> list:
        """Return discovered food names for food listing endpoints."""
        if self._known_food_names:
            return sorted(self._known_food_names)
        return list(self.DEFAULT_DISCOVERY_FOODS)

    def search_foods(self, query: str, limit: int = 25) -> list:
        """Search food names using live providers with a cache-backed fallback."""
        normalized_query = self._normalize_food_text(query)
        if not normalized_query:
            return []

        results = []
        if self.fdc_api_key:
            results.extend(self._search_names_usda_fdc(normalized_query, limit=limit))

        if len(results) < limit:
            remaining = limit - len(results)
            results.extend(self._search_names_openfoodfacts(normalized_query, limit=remaining))

        deduped = []
        seen = set()
        for name in results:
            normalized_name = self._normalize_food_text(name)
            if not normalized_name or normalized_name in seen:
                continue
            seen.add(normalized_name)
            normalized_title = normalized_name.title()
            deduped.append(normalized_title)
            self._known_food_names.add(normalized_title)
            if len(deduped) >= limit:
                break

        if deduped:
            return deduped

        fallback = [name for name in self.get_all_foods() if normalized_query in name.lower()]
        return fallback[:limit]

    def add_food(self, food_name: str, nutrition_data: Dict):
        """Compatibility shim: static food insertion is not supported in real-time mode."""
        logger.warning("add_food ignored for '%s': real-time provider mode does not use a local DB", food_name)

    def _normalize_food_text(self, value: str) -> str:
        if not value:
            return ""
        normalized = value.replace("_", " ").replace("-", " ").strip().lower()
        return " ".join(normalized.split())

    def _get_cached(self, key: str) -> Optional[Dict]:
        entry = self._cache.get(key)
        if not entry:
            return None
        if entry["expires_at"] < time.time():
            self._cache.pop(key, None)
            return None
        return dict(entry["value"])

    def _set_cached(self, key: str, value: Dict) -> None:
        if len(self._cache) >= self.cache_max_entries:
            oldest_key = min(self._cache, key=lambda item: self._cache[item]["expires_at"])
            self._cache.pop(oldest_key, None)

        self._cache[key] = {
            "value": dict(value),
            "expires_at": time.time() + self.cache_ttl_seconds,
        }

    def _request_json(self, *, url: str, method: str = "GET", payload: Optional[Dict] = None) -> Optional[Dict]:
        try:
            body = None
            headers = {"Accept": "application/json", "User-Agent": "food-recognition-app/1.0"}
            if payload is not None:
                body = json.dumps(payload).encode("utf-8")
                headers["Content-Type"] = "application/json"

            request = urllib.request.Request(url=url, method=method, data=body, headers=headers)
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            logger.warning("Nutrition API request failed (%s %s): %s", method, url, exc)
            return None

    def _fetch_from_usda_fdc(self, food_name: str) -> Optional[Dict]:
        encoded_key = urllib.parse.quote(self.fdc_api_key)
        url = f"https://api.nal.usda.gov/fdc/v1/foods/search?api_key={encoded_key}"
        payload = {
            "query": food_name,
            "pageSize": 10,
        }
        data = self._request_json(url=url, method="POST", payload=payload)
        if not data:
            return None

        foods = data.get("foods") or []
        if not foods:
            return None

        best_food = self._pick_best_candidate(food_name=food_name, candidates=foods, descriptor_key="description")
        if not best_food:
            return None

        nutrients = best_food.get("foodNutrients") or []

        calories = self._extract_usda_energy_kcal(nutrients)
        protein = self._extract_usda_nutrient(nutrients, "protein")
        carbs = self._extract_usda_nutrient(nutrients, "carbohydrate")
        fat = self._extract_usda_nutrient(nutrients, "fat")
        fiber = self._extract_usda_nutrient(nutrients, "fiber")
        sugar = self._extract_usda_nutrient(nutrients, "sugar")

        if calories is None and protein is None and carbs is None and fat is None:
            return None

        return self._build_nutrition_response(
            calories=calories if calories is not None else self._calories_from_macros(protein, carbs, fat),
            serving_size=self._derive_usda_serving(best_food),
            protein=protein,
            carbs=carbs,
            fat=fat,
            fiber=fiber,
            sugar=sugar,
            source="usda_fdc",
        )

    def _derive_usda_serving(self, food_item: Dict) -> str:
        serving_size = food_item.get("servingSize")
        serving_unit = food_item.get("servingSizeUnit")
        if serving_size and serving_unit:
            return f"{serving_size} {serving_unit}"
        return "100 g"

    def _extract_usda_energy_kcal(self, nutrients: list) -> Optional[float]:
        kcal = None
        kj = None
        for nutrient in nutrients:
            name = str(nutrient.get("nutrientName", "")).lower()
            value = nutrient.get("value")
            unit = str(nutrient.get("unitName", "")).lower()
            if value is None:
                continue
            if "energy" in name and "kcal" in unit:
                kcal = float(value)
                break
            if "energy" in name and "kj" in unit:
                kj = float(value)

        if kcal is not None:
            return kcal
        if kj is not None:
            return kj / 4.184
        return None

    def _extract_usda_nutrient(self, nutrients: list, token: str) -> Optional[float]:
        token = token.lower()
        candidates = []
        for nutrient in nutrients:
            name = str(nutrient.get("nutrientName", "")).lower()
            if token in name:
                value = nutrient.get("value")
                if value is None:
                    continue
                try:
                    candidates.append(float(value))
                except (TypeError, ValueError):
                    continue

        if not candidates:
            return None

        # Prefer the largest candidate for broad token matches (e.g. carbohydrate variants).
        return max(candidates)

    def _fetch_from_openfoodfacts(self, food_name: str) -> Optional[Dict]:
        query = urllib.parse.quote(food_name)
        url = (
            "https://world.openfoodfacts.org/cgi/search.pl"
            f"?search_terms={query}&search_simple=1&action=process&json=1&page_size=20"
        )
        data = self._request_json(url=url)
        if not data:
            return None

        products = data.get("products") or []
        if not products:
            return None

        best_product = self._pick_best_candidate(food_name=food_name, candidates=products, descriptor_key="product_name")
        if not best_product:
            return None

        nutriments = best_product.get("nutriments") or {}

        calories = self._extract_float(nutriments, ["energy-kcal_100g", "energy-kcal"])
        if calories is None:
            kj = self._extract_float(nutriments, ["energy_100g", "energy"])
            if kj is not None:
                calories = kj / 4.184

        protein = self._extract_float(nutriments, ["proteins_100g", "proteins"])
        carbs = self._extract_float(nutriments, ["carbohydrates_100g", "carbohydrates"])
        fat = self._extract_float(nutriments, ["fat_100g", "fat"])
        fiber = self._extract_float(nutriments, ["fiber_100g", "fiber"])
        sugar = self._extract_float(nutriments, ["sugars_100g", "sugars"])

        if calories is None and protein is None and carbs is None and fat is None:
            return None

        serving_size = str(best_product.get("serving_size") or "100 g")

        return self._build_nutrition_response(
            calories=calories if calories is not None else self._calories_from_macros(protein, carbs, fat),
            serving_size=serving_size,
            protein=protein,
            carbs=carbs,
            fat=fat,
            fiber=fiber,
            sugar=sugar,
            source="openfoodfacts",
        )

    def _search_names_usda_fdc(self, query: str, limit: int) -> list:
        encoded_key = urllib.parse.quote(self.fdc_api_key)
        url = f"https://api.nal.usda.gov/fdc/v1/foods/search?api_key={encoded_key}"
        payload = {
            "query": query,
            "pageSize": max(min(limit, 50), 1),
        }
        data = self._request_json(url=url, method="POST", payload=payload)
        if not data:
            return []

        results = []
        for item in data.get("foods", []):
            name = str(item.get("description", "")).strip()
            if name:
                results.append(name)
        return results

    def _search_names_openfoodfacts(self, query: str, limit: int) -> list:
        encoded_query = urllib.parse.quote(query)
        url = (
            "https://world.openfoodfacts.org/cgi/search.pl"
            f"?search_terms={encoded_query}&search_simple=1&action=process&json=1&page_size={max(min(limit, 50), 1)}"
        )
        data = self._request_json(url=url)
        if not data:
            return []

        results = []
        for item in data.get("products", []):
            name = str(item.get("product_name", "")).strip()
            if name:
                results.append(name)
        return results

    def _pick_best_candidate(self, *, food_name: str, candidates: list, descriptor_key: str) -> Optional[Dict]:
        query_tokens = set(self._normalize_food_text(food_name).split())
        best_score = -1
        best_item = None

        for item in candidates:
            descriptor = self._normalize_food_text(str(item.get(descriptor_key, "")))
            if not descriptor:
                continue

            descriptor_tokens = set(descriptor.split())
            overlap = len(query_tokens.intersection(descriptor_tokens))

            nutrient_bonus = 0
            if isinstance(item, dict):
                nutriments = item.get("nutriments")
                food_nutrients = item.get("foodNutrients")
                if isinstance(nutriments, dict) and nutriments:
                    nutrient_bonus = 1
                elif isinstance(food_nutrients, list) and food_nutrients:
                    nutrient_bonus = 1

            score = overlap * 3 + nutrient_bonus
            if descriptor == self._normalize_food_text(food_name):
                score += 5

            if score > best_score:
                best_score = score
                best_item = item

        return best_item

    def _extract_float(self, payload: Dict, keys: list) -> Optional[float]:
        for key in keys:
            value = payload.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    def _calories_from_macros(
        self,
        protein: Optional[float],
        carbs: Optional[float],
        fat: Optional[float],
    ) -> float:
        protein_val = protein or 0.0
        carbs_val = carbs or 0.0
        fat_val = fat or 0.0
        return protein_val * 4 + carbs_val * 4 + fat_val * 9

    def _format_grams(self, value: Optional[float]) -> str:
        if value is None:
            return "N/A"
        rounded = round(float(value), 2)
        return f"{rounded}g"

    def _estimate_macros_from_calories(self, food_name: str, calories: float) -> Dict[str, float]:
        normalized = self._normalize_food_text(food_name)

        # Balanced default split: 20% protein, 50% carbs, 30% fat.
        protein_pct = 0.20
        carbs_pct = 0.50
        fat_pct = 0.30

        if any(token in normalized for token in ["chicken", "beef", "fish", "meat", "steak", "egg", "pork", "lamb", "tuna"]):
            protein_pct, carbs_pct, fat_pct = 0.45, 0.10, 0.45
        elif any(token in normalized for token in ["rice", "bread", "pasta", "noodle", "spaghetti", "pizza", "sandwich"]):
            protein_pct, carbs_pct, fat_pct = 0.16, 0.60, 0.24
        elif any(token in normalized for token in ["salad", "apple", "banana", "orange", "fruit", "kiwi", "strawberry", "grape"]):
            protein_pct, carbs_pct, fat_pct = 0.10, 0.75, 0.15
        elif any(token in normalized for token in ["burger", "fries", "donut", "cake", "cookie", "ice cream"]):
            protein_pct, carbs_pct, fat_pct = 0.12, 0.48, 0.40

        protein = max((calories * protein_pct) / 4.0, 0.0)
        carbs = max((calories * carbs_pct) / 4.0, 0.0)
        fat = max((calories * fat_pct) / 9.0, 0.0)

        fiber = max(carbs * 0.10, 0.0)
        sugar = max(carbs * 0.30, 0.0)

        return {
            "protein": round(protein, 2),
            "carbs": round(carbs, 2),
            "fat": round(fat, 2),
            "fiber": round(fiber, 2),
            "sugar": round(sugar, 2),
        }

    def _build_nutrition_response(
        self,
        *,
        calories: float,
        serving_size: str,
        protein: Optional[float],
        carbs: Optional[float],
        fat: Optional[float],
        fiber: Optional[float],
        sugar: Optional[float],
        source: str,
    ) -> Dict:
        return {
            "calories": max(int(round(calories)), 0),
            "serving_size": serving_size,
            "nutritional_info": {
                "protein": self._format_grams(protein),
                "carbs": self._format_grams(carbs),
                "fat": self._format_grams(fat),
                "fiber": self._format_grams(fiber),
                "sugar": self._format_grams(sugar),
            },
            "source": source,
        }

    def _fallback_estimate(self, *, food_name: str, confidence: float) -> Dict:
        confidence = min(max(float(confidence), 0.15), 1.0)
        calories = 140 + (140 * confidence)
        macros = self._estimate_macros_from_calories(food_name, calories)

        return {
            "calories": int(round(calories)),
            "serving_size": "1 serving",
            "nutritional_info": {
                "protein": self._format_grams(macros["protein"]),
                "carbs": self._format_grams(macros["carbs"]),
                "fat": self._format_grams(macros["fat"]),
                "fiber": self._format_grams(macros["fiber"]),
                "sugar": self._format_grams(macros["sugar"]),
            },
            "source": "fallback_estimate",
            "note": f"Estimated values for '{food_name}' - live nutrition source unavailable",
        }
