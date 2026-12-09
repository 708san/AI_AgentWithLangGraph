import base64
import requests
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv

MAX_DISTANCE = 1.3


def _cached_gestalt_results(image_path: str, depth: int):
    cache_dir = os.getenv("GESTALT_MATCHER_CACHE_DIR")
    image_id = os.getenv("GESTALT_MATCHER_CACHE_IMAGE_ID")
    patient_id = os.getenv("GESTALT_MATCHER_CACHE_PATIENT_ID")
    if not cache_dir or not image_id:
        return None
    path = Path(cache_dir) / f"{image_id}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if str(payload.get("image_id")) != str(image_id):
            raise ValueError("cache image_id does not match requested image")
        if patient_id and str(payload.get("patient_id")) != str(patient_id):
            raise ValueError("cache patient_id does not match requested patient")
        result = payload.get("result")
        if not isinstance(result, dict) or result.get("status") != "ok":
            raise ValueError("cache result status is not ok")
        ranking = result.get("ranking")
        if not isinstance(ranking, list) or not ranking:
            raise ValueError("cache result is not a non-empty successful ranking")
        if any(not isinstance(item, dict) for item in ranking):
            raise ValueError("cache ranking contains a non-object row")
        ranks = [item.get("rank") for item in ranking]
        if ranks != list(range(1, len(ranking) + 1)):
            raise ValueError("cache ranking sequence is invalid")
        if any(not str(item.get("syndrome_name") or "").strip() for item in ranking):
            raise ValueError("cache ranking contains an empty syndrome_name")
        return ranking[:depth + 4]
    except (OSError, json.JSONDecodeError, AttributeError, TypeError, ValueError) as exc:
        if os.getenv("GESTALT_MATCHER_CACHE_ONLY", "0") == "1":
            raise RuntimeError(f"GestaltMatcher cache invalid for image_id={image_id}: {exc}") from exc
        print(f"[GestaltMatcher] cache miss/invalid image_id={image_id}: {exc}")
        return None

def call_gestalt_matcher_api(image_path: str, depth: int, max_retries=3):
    """
    画像ファイルのパスを受け取り、GestaltMatcher APIを叩いて
    suggested_genes_listの上位(depth+2)件だけをリストで返す関数。
    認証情報は環境変数 GESTALT_API_USER, GESTALT_API_PASS から取得

    Args:
        image_path (str): 画像ファイルのパス
        depth (int): 返す件数を決めるための基準
        max_retries (int): 最大リトライ回数

    Returns:
        list: suggested_genes_listの上位(depth+2)件
    """
    cached = _cached_gestalt_results(image_path, depth)
    if cached is not None:
        print(f"[GestaltMatcher] cache hit image_id={os.getenv('GESTALT_MATCHER_CACHE_IMAGE_ID')} ({len(cached)} rows)")
        return cached
    if os.getenv("GESTALT_MATCHER_CACHE_ONLY", "0") == "1":
        raise RuntimeError(
            "GestaltMatcher cache-only mode requires GESTALT_MATCHER_CACHE_DIR and "
            "GESTALT_MATCHER_CACHE_IMAGE_ID"
        )

    load_dotenv()
    old_api_url = "https://pubcasefinder.dbcls.jp/gm_endpoint/predict"
    api_url = "https://staging-pubcasefinder.dbcls.jp/gm_endpoint/predict"
    username = os.environ.get("GESTALT_API_USER")
    password = os.environ.get("GESTALT_API_PASS")
    if not username or not password:
        raise ValueError("環境変数 GESTALT_API_USER または GESTALT_API_PASS が設定されていません。")

    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")

    headers = {"Content-Type": "application/json"}
    payload = {"img": img_b64}

    for attempt in range(max_retries):
        try:
            response = requests.post(
                api_url,
                headers=headers,
                data=json.dumps(payload),
                auth=(username, password),
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            syndromes = result.get("suggested_syndromes_list", [])
            # Return only the top depth + 4 items
            syndromes = syndromes[:depth + 4]
            # Remove distance and gestalt_score and replace with a single score value
            # New score is normalized to 0-1 range rather than 0-1.3 distance

            for syndrome in syndromes:
                distance = syndrome.get("distance") or syndrome.get("gestalt_score")
                if distance is not None:
                    distance = float(distance)
                    score = (MAX_DISTANCE - distance) / MAX_DISTANCE
                else:
                    score = 0.0
                syndrome["score"] = score

            return syndromes
            
        except Exception as e:
            print(f"[GestaltMatcher] API失敗 (試行 {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # 指数バックオフ: 1秒, 2秒, 4秒
                print(f"  {wait_time}秒後にリトライします...")
                time.sleep(wait_time)
            else:
                print("  最大リトライ回数に達しました。空のリストを返します。")
                return []
