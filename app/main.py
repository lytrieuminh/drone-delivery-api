from fastapi import FastAPI, HTTPException

from app.model import optimize_charging_stations
from app.schemas import OptimizationRequest, OptimizationResponse

app = FastAPI(
    title="Drone Delivery Charging Station API",
    description="REST API that optimizes drone charging station locations using K-Means clustering.",
    version="1.0.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple health check endpoint to verify the service is running."""
    return {"status": "ok"}


@app.post("/optimize", response_model=OptimizationResponse)
def optimize_stations(payload: OptimizationRequest) -> OptimizationResponse:
    """
    Accept a list of delivery coordinates and return optimal charging station locations.
    """
    try:
        return optimize_charging_stations(
            deliveries=payload.deliveries,
            n_clusters=payload.n_clusters,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc