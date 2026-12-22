from typing import List
from pydantic import BaseModel, Field


class DeliveryPoint(BaseModel):
    """Represents a single customer delivery coordinate."""
    client_id: str | None = Field(default=None, description="Optional customer identifier")
    x: float = Field(..., description="X coordinate of the delivery location")
    y: float = Field(..., description="Y coordinate of the delivery location")


class OptimizationRequest(BaseModel):
    """Input payload for drone charging station optimization."""
    deliveries: List[DeliveryPoint] = Field(
        ...,
        min_length=2,
        description="List of delivery coordinates (minimum 2 points required)"
    )
    n_clusters: int | None = Field(
        default=None,
        ge=2,
        le=10,
        description="Number of charging stations (clusters). If omitted, the API selects the optimal k using Silhouette Score."
    )


class StationCenter(BaseModel):
    """Coordinates of an optimized charging station (cluster centroid)."""
    cluster_id: int
    x: float
    y: float
    assigned_deliveries: int


class OptimizationResponse(BaseModel):
    """Output payload containing optimal station locations and metrics."""
    optimal_k: int
    silhouette_score: float
    stations: List[StationCenter]
    assignments: List[int] = Field(
        description="Cluster index assigned to each delivery point, matching the input order"
    )