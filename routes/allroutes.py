import os
from secrets import compare_digest
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException
from modules.data_loader.data_loader_service import router as data_loader_router
from modules.data_loader.data_query_service import router as data_query_router

def require_service_key(
    key: Annotated[str | None, Header(alias="X-VectorIQ-Service-Key")] = None,
) -> None:
    expected = os.environ.get("VECTOR_FASTAPI_SERVICE_KEY", "").encode()
    if len(expected) < 32:
        raise HTTPException(status_code=503, detail="RAG service is unavailable")
    if not key or not compare_digest(key.encode(), expected):
        raise HTTPException(status_code=401, detail="Unauthorized")


routers = APIRouter(dependencies=[Depends(require_service_key)])

# include the data_loader router under a clear prefix
routers.include_router(data_loader_router)
routers.include_router(data_query_router)


