import os
import logging
import requests
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

CLIENT_ID = os.getenv("TWITCH_CLIENT_ID")
CLIENT_SECRET = os.getenv("TWITCH_CLIENT_SECRET")

def _get_token() -> Optional[str]:
    if not CLIENT_ID or not CLIENT_SECRET:
        return None
    try:
        resp = requests.post(
            "https://id.twitch.tv/oauth2/token",
            params={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET, "grant_type": "client_credentials"},
            timeout=10
        )
        resp.raise_for_status()
        return resp.json().get("access_token")
    except Exception as e:
        logger.warning(f"Twitch token failed: {e}")
        return None

def twitch_helix(user_logins: List[str]) -> List[Dict]:
    """Fetch via Helix API (requires token)."""
    token = _get_token()
    if not token:
        return []
    try:
        headers = {"Client-ID": CLIENT_ID, "Authorization": f"Bearer {token}"}
        params = {"user_login": user_logins}
        resp = requests.get("https://api.twitch.tv/helix/streams", headers=headers, params=params, timeout=10)
        if resp.status_code == 401:
            return []
        resp.raise_for_status()
        return resp.json().get("data", [])
    except Exception as e:
        logger.warning(f"Helix failed, falling back to GQL: {e}")
        return []

def twitch_gql(user_logins: List[str]) -> List[Dict]:
    """Fetch via GraphQL (no auth needed, but rate limited)."""
    query = """
    query($logins: [String!]!) {
        users(logins: $logins) {
            id, login, displayName,
            stream { id, title, viewersCount, game { name }, type }
        }
    }
    """
    try:
        resp = requests.post(
            "https://gql.twitch.tv/gql",
            json={"query": query, "variables": {"logins": user_logins}},
            headers={"Client-ID": "kimne78kx3ncx6brgo4mv6wki5h1ko"},
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json()
        users = data.get("data", {}).get("users", [])
        result = []
        for u in users:
            if u.get("stream"):
                s = u["stream"]
                result.append({
                    "user_id": u["id"],
                    "user_login": u["login"],
                    "user_name": u["displayName"],
                    "title": s.get("title"),
                    "viewer_count": s.get("viewersCount"),
                    "game_name": s.get("game", {}).get("name") if s.get("game") else "",
                    "type": s.get("type", "live"),
                })
        return result
    except Exception as e:
        logger.warning(f"GQL failed: {e}")
        return []

def get_streams(user_logins: List[str]) -> List[Dict]:
    """Try Helix first, fallback to GQL."""
    result = twitch_helix(user_logins)
    if result:
        return result
    logger.info("Helix empty/failed, trying GQL fallback")
    return twitch_gql(user_logins)