"""Service for CSV dataset validation, ingestion, duplicate detection, and starter seeding."""

import io
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Optional

import pandas as pd

from app.core.config import Settings
from app.core.exceptions import PayloadTooLargeError, ValidationAppError
from app.database.repository import ProjectRepository
from app.ml.preprocessing import normalize_text

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"project_id", "project_title", "project_abstract"}
OPTIONAL_COLUMNS = {"overlap_label"}


class DatasetService:
    """Validates and manages reference project datasets."""

    def __init__(self, settings: Settings, repository: ProjectRepository) -> None:
        self.settings = settings
        self.repository = repository

    def seed_starter_data_if_empty(self) -> None:
        """Seed starter reference projects once when the database starts completely empty."""
        if not self.settings.AUTO_SEED_STARTER_DATA:
            return
        if self.repository.count_reference_projects() > 0:
            return

        starter_path: Path = self.settings.resolve_path(self.settings.STARTER_DATA_PATH)
        if not starter_path.exists():
            logger.info("Starter dataset file not found; starting with empty reference corpus.")
            return

        try:
            raw_bytes = starter_path.read_bytes()
            result = self.ingest_csv_bytes(
                filename=starter_path.name,
                content=raw_bytes,
                source="starter",
                dry_run=False,
            )
            logger.info("Seeded %d starter reference records.", result["inserted_rows"])
        except Exception as exc:
            logger.warning("Could not seed starter dataset: %s", exc)

    def ingest_csv_bytes(
        self,
        filename: str,
        content: bytes,
        source: str = "upload",
        dry_run: bool = False,
    ) -> dict:
        if not filename or not filename.lower().endswith(".csv"):
            raise ValidationAppError("Only .csv files are supported for dataset upload.")

        if len(content) == 0:
            raise ValidationAppError("Uploaded CSV file is empty.")

        if len(content) > self.settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"Uploaded file exceeds the maximum allowed size of {self.settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        try:
            text_stream = io.StringIO(content.decode("utf-8-sig"))
            df = pd.read_csv(text_stream, dtype=str, keep_default_na=False)
        except UnicodeDecodeError as exc:
            raise ValidationAppError("CSV file must be UTF-8 encoded.") from exc
        except pd.errors.EmptyDataError as exc:
            raise ValidationAppError("CSV file contains no header or data rows.") from exc
        except Exception as exc:
            raise ValidationAppError("Could not parse CSV file. Ensure valid comma-separated formatting.") from exc

        # Normalize column names (strip accidental whitespace).
        df.columns = [str(col).strip() for col in df.columns]
        columns_set = set(df.columns)
        missing_cols = sorted(REQUIRED_COLUMNS - columns_set)
        if missing_cols:
            raise ValidationAppError(
                f"Missing required CSV column(s): {', '.join(missing_cols)}. "
                "Required columns: project_id, project_title, project_abstract (optional: overlap_label)."
            )

        has_label_col = "overlap_label" in columns_set
        total_rows = len(df)
        if total_rows == 0:
            raise ValidationAppError("CSV header is valid, but the file contains zero project rows.")

        warnings: List[str] = []
        valid_records: List[dict] = []
        preview_rows: List[dict] = []
        seen_ids: Counter = Counter()
        seen_content: dict[tuple, List[str]] = defaultdict(list)
        skipped_invalid = 0
        labeled_in_file = 0

        for idx, row in df.iterrows():
            row_num = int(idx) + 2  # Account for 1-based header row
            pid = str(row.get("project_id", "")).strip()
            title = str(row.get("project_title", "")).strip()
            abstract = str(row.get("project_abstract", "")).strip()
            raw_label = str(row.get("overlap_label", "")).strip() if has_label_col else ""
            label: Optional[str] = raw_label if raw_label else None

            if not pid or not title or not abstract:
                skipped_invalid += 1
                if len(warnings) < 15:
                    warnings.append(f"Row {row_num}: skipped due to empty project_id, project_title, or project_abstract.")
                if len(preview_rows) < 25:
                    preview_rows.append({
                        "project_id": pid or f"ROW-{row_num}",
                        "project_title": title or "(missing title)",
                        "project_abstract_snippet": (abstract[:120] + "...") if len(abstract) > 120 else (abstract or "(missing abstract)"),
                        "overlap_label": label,
                        "status": "invalid_missing_fields",
                    })
                continue

            if len(title) > self.settings.MAX_TITLE_LENGTH:
                title = title[: self.settings.MAX_TITLE_LENGTH]
                if len(warnings) < 15:
                    warnings.append(f"Row {row_num} ({pid}): title truncated to {self.settings.MAX_TITLE_LENGTH} chars.")

            if len(abstract) > self.settings.MAX_ABSTRACT_LENGTH:
                abstract = abstract[: self.settings.MAX_ABSTRACT_LENGTH]
                if len(warnings) < 15:
                    warnings.append(f"Row {row_num} ({pid}): abstract truncated to {self.settings.MAX_ABSTRACT_LENGTH} chars.")

            norm_title = normalize_text(title)
            norm_abstract = normalize_text(abstract)
            if not norm_title or not norm_abstract:
                skipped_invalid += 1
                if len(warnings) < 15:
                    warnings.append(f"Row {row_num} ({pid}): skipped because title/abstract lacks alphanumeric tokens.")
                continue

            seen_ids[pid] += 1
            seen_content[(norm_title, norm_abstract)].append(title)
            if label is not None:
                labeled_in_file += 1

            record = {
                "project_id": pid,
                "project_title": title,
                "project_abstract": abstract,
                "overlap_label": label,
            }
            valid_records.append(record)

            if len(preview_rows) < 25:
                preview_rows.append({
                    "project_id": pid,
                    "project_title": title,
                    "project_abstract_snippet": (abstract[:140] + "...") if len(abstract) > 140 else abstract,
                    "overlap_label": label,
                    "status": "duplicate_id_in_file" if seen_ids[pid] > 1 else "valid",
                })

        if not valid_records:
            raise ValidationAppError("No valid project records were found in the uploaded CSV.")

        duplicate_ids = sorted([pid for pid, cnt in seen_ids.items() if cnt > 1])
        duplicate_titles = [titles[0] for titles in seen_content.values() if len(titles) > 1]

        if duplicate_ids:
            warnings.append(
                f"Detected {len(duplicate_ids)} duplicate project_id value(s) within the CSV; later rows overwrite earlier rows."
            )
        if duplicate_titles:
            warnings.append(
                f"Detected {len(duplicate_titles)} duplicate title/abstract content group(s) within the CSV."
            )
        if has_label_col and labeled_in_file == 0:
            warnings.append("'overlap_label' column is present, but all rows have blank labels.")

        inserted_rows = 0
        updated_rows = 0
        if not dry_run:
            # Deduplicate by project_id preserving last occurrence before DB upsert
            deduped_map = {rec["project_id"]: rec for rec in valid_records}
            inserted_rows, updated_rows = self.repository.upsert_reference_records(
                list(deduped_map.values()),
                source=source,
            )

        return {
            "filename": Path(filename).name,
            "total_rows_in_file": total_rows,
            "valid_rows": len(valid_records),
            "inserted_rows": inserted_rows,
            "updated_rows": updated_rows,
            "skipped_invalid_rows": skipped_invalid,
            "has_overlap_label_column": has_label_col,
            "labeled_rows_in_file": labeled_in_file,
            "validation_warnings": warnings,
            "duplicates_detected": {
                "duplicate_id_count": len(duplicate_ids),
                "duplicate_content_count": len(duplicate_titles),
                "duplicate_ids": duplicate_ids[:10],
                "duplicate_titles": duplicate_titles[:10],
            },
            "preview": preview_rows,
        }
