"""Pydantic schemas for dataset upload, inspection, and record management."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class ReferenceProjectCreate(BaseModel):
    """Schema for adding a single reference project record."""

    project_id: str = Field(..., min_length=1, max_length=64)
    project_title: str = Field(..., min_length=3, max_length=300)
    project_abstract: str = Field(..., min_length=10, max_length=10000)
    overlap_label: Optional[str] = Field(default=None, max_length=100)

    @field_validator("project_id", "project_title", "project_abstract")
    @classmethod
    def require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @field_validator("overlap_label")
    @classmethod
    def clean_optional_label(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class ReferenceProjectUpdate(BaseModel):
    """Schema for editing an existing reference project record."""

    project_title: str = Field(..., min_length=3, max_length=300)
    project_abstract: str = Field(..., min_length=10, max_length=10000)
    overlap_label: Optional[str] = Field(default=None, max_length=100)

    @field_validator("project_title", "project_abstract")
    @classmethod
    def require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @field_validator("overlap_label")
    @classmethod
    def clean_optional_label(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class ReferenceProjectRecord(BaseModel):
    """Stored reference project representation."""

    project_id: str
    project_title: str
    project_abstract: str
    overlap_label: Optional[str] = None
    source: str
    created_at: str


class DatasetUploadPreviewRow(BaseModel):
    """Preview row returned from CSV upload/validation."""

    project_id: str
    project_title: str
    project_abstract_snippet: str
    overlap_label: Optional[str] = None
    status: str


class DuplicateSummary(BaseModel):
    """Detected duplicates in the dataset or uploaded CSV."""

    duplicate_id_count: int
    duplicate_content_count: int
    duplicate_ids: List[str]
    duplicate_titles: List[str]


class DatasetUploadResponse(BaseModel):
    """Result of uploading and validating a CSV dataset."""

    filename: str
    total_rows_in_file: int
    valid_rows: int
    inserted_rows: int
    updated_rows: int
    skipped_invalid_rows: int
    has_overlap_label_column: bool
    labeled_rows_in_file: int
    validation_warnings: List[str]
    duplicates_detected: DuplicateSummary
    preview: List[DatasetUploadPreviewRow]


class DatasetStatsResponse(BaseModel):
    """Aggregate statistics of the stored reference dataset."""

    total_records: int
    labeled_records: int
    unlabeled_records: int
    distinct_labels: int
    label_distribution: Dict[str, int]
    average_title_words: float
    average_abstract_words: float
    duplicate_content_groups: int
    dataset_version: str
    last_updated_at: Optional[str] = None
    eligible_for_supervised_training: bool = False
    training_eligibility_reason: str = "Supervised training is not required for project analysis."


class DatasetRecordsResponse(BaseModel):
    """List of stored reference records for inspection."""

    total: int
    records: List[ReferenceProjectRecord]
