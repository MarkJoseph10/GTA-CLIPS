import os
import json
import time
import hashlib
import logging
from typing import Optional

logger = logging.getLogger(__name__)

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "cache", "translations")
os.makedirs(CACHE_DIR, exist_ok=True)

def _cache_key(text: str, target_lang: str) -> str:
    h = hashlib.sha256(f"{text}:{target_lang}".encode()).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"{h}.json")

def _load_cache(key: str) -> Optional[str]:
    try:
        if os.path.exists(key):
            with open(key, "r", encoding="utf-8") as f:
                data = json.load(f)
                if time.time() - data.get("ts", 0) < 86400 * 30:
                    return data.get("text")
    except Exception:
        pass
    return None

def _save_cache(key: str, text: str):
    try:
        with open(key, "w", encoding="utf-8") as f:
            json.dump({"text": text, "ts": time.time()}, f, ensure_ascii=False)
    except Exception:
        pass

def tr(text: str, target_lang: str = "en", source_lang: str = "auto") -> str:
    """Translate with disk cache + 3 retries."""
    if not text or not text.strip():
        return text
    
    key = _cache_key(text, target_lang)
    cached = _load_cache(key)
    if cached:
        return cached
    
    for attempt in range(3):
        try:
            from deep_translator import GoogleTranslator
            result = GoogleTranslator(source=source_lang, target=target_lang).translate(text)
            if result:
                _save_cache(key, result)
                return result
        except Exception as e:
            logger.warning(f"Translation attempt {attempt+1} failed: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)
    
    logger.error(f"Translation failed after retries: {text[:50]}...")
    return text