"""Pydantic schema for health check endpoint."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    database_connected: bool
    reference_projects_count: int
    gemini_configured: bool = False
    gemini_model: str = ""
    classifier_trained: bool = False
