import asyncio

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from voice_agent.search.index import DEFAULT_SEARCH_LIMIT, MAX_SEARCH_LIMIT, SearchIndex
from voice_agent.storage.sessions import VALID_MODES


def register_search_routes(app: FastAPI, *, search_index: SearchIndex) -> None:
    @app.get("/api/search")
    async def search_sessions(
        q: str = "",
        mode: str | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> Response:
        if mode is not None and mode != "" and mode not in VALID_MODES:
            return JSONResponse({"detail": "invalid mode"}, status_code=400)
        resolved_mode = mode if mode in VALID_MODES else None
        capped_limit = max(1, min(limit, MAX_SEARCH_LIMIT))
        result = await asyncio.to_thread(
            search_index.search, q, mode=resolved_mode, limit=capped_limit
        )
        return JSONResponse(result)
