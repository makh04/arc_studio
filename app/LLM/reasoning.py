import json
import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import APIRouter, Body, Header, HTTPException

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

router = APIRouter()


@router.post("/reason")
async def reason(
    question: str = Body(..., embed=True),
    email: str = Header(...),
) -> dict[str, Any]:
    supabase_url = os.getenv("SUPABASE_DATABASE_URL")
    supabase_key = os.getenv("SUPABASE_API")
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not supabase_url or not supabase_key or not groq_api_key:
        raise HTTPException(
            status_code=500,
            detail="SUPABASE_DATABASE_URL, SUPABASE_API, and GROQ_API_KEY must be set",
        )

    supabase_headers = {
        "apikey": supabase_key,
        "Authorization": f"Bearer {supabase_key}",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            credentials_response = await client.get(
                f"{supabase_url.rstrip('/')}/rest/v1/credentials",
                headers=supabase_headers,
                params={"select": "shop_id, shop_overview","email": f"ilike.{email.strip()}", "limit": "1"},
            )
            credentials_response.raise_for_status()
            credentials = credentials_response.json()
            if not credentials:
                raise HTTPException(status_code=404, detail=f"No shop found for this email. Response: {credentials_response.text[:200]}")

            shop_id = credentials[0]["shop_id"]
            overview = credentials[0].get("shop_overview")
            if not overview:
                raise HTTPException(status_code=404, detail=f"Shop overview not found in credentials")

            reasoning_response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq_api_key}"},
                json={
                    "model": "qwen/qwen3.8-27b",
                    "messages": [
                        {
                            "role": "system",
                            "content": json.dumps(overview, ensure_ascii=False),
                        },
                        {"role": "user", "content": question},
                    ],
                },
            )
            reasoning_response.raise_for_status()
            result = reasoning_response.json()
        except httpx.HTTPStatusError as exc:
            detail = f"API request failed: {exc.response.status_code} - {exc.response.text[:200]}"
            raise HTTPException(
                status_code=502,
                detail=detail,
            ) from exc
        except httpx.RequestError as exc:
            detail = f"Connection error: {str(exc)}"
            raise HTTPException(
                status_code=502,
                detail=detail,
            ) from exc

    try:
        answer = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise HTTPException(
            status_code=502,
            detail="The reasoning API returned an invalid response",
        ) from exc

    return {"shop_id": shop_id, "answer": answer}