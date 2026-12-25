from fastapi import APIRouter, HTTPException, Query
from .shared import checked
from .ledger import ledger, Review
from algorithms.fusion.schema import Association, FusionOutput
from algorithms.fusion.rules import fuse

router = APIRouter(prefix="/api/wo03", tags=["03-3"])


@router.post("/fusion", response_model=FusionOutput)
def merge(item: Association):
    with checked("fusion"):
        # This route is stateless. Only the full pipeline can persist model-verified events.
        return fuse(item)


@router.get("/events")
def events(conflicts: bool = False, review: bool = False, limit: int = Query(100, ge=1, le=200)):
    return ledger.list(conflicts, review, limit)


@router.get("/events/{key}")
def event(key: str):
    with checked("event"):
        try:
            return ledger.get(key)
        except KeyError:
            raise HTTPException(404, "找不到该检测记录") from None


@router.post("/events/{key}/review")
def review(key: str, entry: Review):
    with checked("review"):
        try:
            return ledger.append(key, entry)
        except KeyError:
            raise HTTPException(404, "找不到该检测记录") from None
