"""Data access repository for reference projects and analysis history."""

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from app.database.connection import DatabaseManager
from app.ml.preprocessing import normalize_text
from app.ml.similarity import ReferenceRecordInput


class ProjectRepository:
    """Encapsulates all SQLite CRUD operations."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def count_reference_projects(self) -> int:
        with self.db.get_connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM reference_projects").fetchone()
            return int(row["cnt"]) if row else 0

    def get_all_reference_inputs(self) -> List[ReferenceRecordInput]:
        with self.db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT project_id, project_title, project_abstract, overlap_label
                FROM reference_projects
                ORDER BY id ASC
                """
            ).fetchall()
        return [
            ReferenceRecordInput(
                project_id=row["project_id"],
                project_title=row["project_title"],
                project_abstract=row["project_abstract"],
                overlap_label=row["overlap_label"],
            )
            for row in rows
        ]

    def list_reference_records(self, search: Optional[str] = None, limit: int = 200) -> Tuple[int, List[dict]]:
        with self.db.get_connection() as conn:
            if search and search.strip():
                pattern = f"%{search.strip()}%"
                total_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM reference_projects
                    WHERE project_id LIKE ? OR project_title LIKE ? OR project_abstract LIKE ? OR COALESCE(overlap_label, '') LIKE ?
                    """,
                    (pattern, pattern, pattern, pattern),
                ).fetchone()
                rows = conn.execute(
                    """
                    SELECT project_id, project_title, project_abstract, overlap_label, source, created_at
                    FROM reference_projects
                    WHERE project_id LIKE ? OR project_title LIKE ? OR project_abstract LIKE ? OR COALESCE(overlap_label, '') LIKE ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (pattern, pattern, pattern, pattern, limit),
                ).fetchall()
            else:
                total_row = conn.execute("SELECT COUNT(*) AS cnt FROM reference_projects").fetchone()
                rows = conn.execute(
                    """
                    SELECT project_id, project_title, project_abstract, overlap_label, source, created_at
                    FROM reference_projects
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        total = int(total_row["cnt"]) if total_row else 0
        records = [dict(row) for row in rows]
        return total, records

    def upsert_reference_records(
        self,
        records: List[dict],
        source: str = "upload",
    ) -> Tuple[int, int]:
        """Insert or update reference project rows by project_id. Returns (inserted, updated)."""
        now = datetime.now(timezone.utc).isoformat()
        inserted = 0
        updated = 0

        with self.db.get_connection() as conn:
            existing_rows = conn.execute("SELECT project_id FROM reference_projects").fetchall()
            existing_ids = {row["project_id"] for row in existing_rows}

            for rec in records:
                pid = rec["project_id"]
                title = rec["project_title"]
                abstract = rec["project_abstract"]
                label = rec.get("overlap_label")
                norm_title = normalize_text(title)
                norm_abstract = normalize_text(abstract)

                if pid in existing_ids:
                    conn.execute(
                        """
                        UPDATE reference_projects
                        SET project_title = ?,
                            project_abstract = ?,
                            overlap_label = ?,
                            normalized_title = ?,
                            normalized_abstract = ?,
                            source = ?
                        WHERE project_id = ?
                        """,
                        (title, abstract, label, norm_title, norm_abstract, source, pid),
                    )
                    updated += 1
                else:
                    conn.execute(
                        """
                        INSERT INTO reference_projects (
                            project_id, project_title, project_abstract, overlap_label,
                            normalized_title, normalized_abstract, source, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (pid, title, abstract, label, norm_title, norm_abstract, source, now),
                    )
                    existing_ids.add(pid)
                    inserted += 1

            conn.commit()
        return inserted, updated

    def delete_reference_record(self, project_id: str) -> bool:
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM reference_projects WHERE project_id = ?",
                (project_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def update_reference_record(
        self,
        project_id: str,
        project_title: str,
        project_abstract: str,
        overlap_label: Optional[str] = None,
    ) -> Optional[dict]:
        norm_title = normalize_text(project_title)
        norm_abstract = normalize_text(project_abstract)
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE reference_projects
                SET project_title = ?,
                    project_abstract = ?,
                    overlap_label = ?,
                    normalized_title = ?,
                    normalized_abstract = ?
                WHERE project_id = ?
                """,
                (project_title, project_abstract, overlap_label, norm_title, norm_abstract, project_id),
            )
            conn.commit()
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT project_id, project_title, project_abstract, overlap_label, source, created_at
                FROM reference_projects
                WHERE project_id = ?
                """,
                (project_id,),
            ).fetchone()
        return dict(row) if row else None

    def export_reference_records(self) -> List[dict]:
        with self.db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT project_id, project_title, project_abstract, overlap_label, source, created_at
                FROM reference_projects
                ORDER BY id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_dataset_stats(self, min_samples: int = 12, min_per_class: int = 4) -> dict:
        with self.db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT project_id, project_title, project_abstract, overlap_label,
                       normalized_title, normalized_abstract, created_at
                FROM reference_projects
                ORDER BY project_id ASC
                """
            ).fetchall()

        total_records = len(rows)
        if total_records == 0:
            return {
                "total_records": 0,
                "labeled_records": 0,
                "unlabeled_records": 0,
                "distinct_labels": 0,
                "label_distribution": {},
                "average_title_words": 0.0,
                "average_abstract_words": 0.0,
                "duplicate_content_groups": 0,
                "dataset_version": "v0-empty",
                "last_updated_at": None,
                "eligible_for_supervised_training": False,
                "training_eligibility_reason": "Supervised classifier training is not required.",
            }

        labels: List[str] = []
        title_word_counts: List[int] = []
        abstract_word_counts: List[int] = []
        content_groups: Dict[tuple, int] = defaultdict(int)
        hasher = hashlib.sha256()
        latest_ts: Optional[str] = None

        for row in rows:
            lbl = row["overlap_label"]
            if lbl and lbl.strip():
                labels.append(lbl.strip())
            title_word_counts.append(len(row["project_title"].split()))
            abstract_word_counts.append(len(row["project_abstract"].split()))
            content_groups[(row["normalized_title"], row["normalized_abstract"])] += 1
            hasher.update(f"{row['project_id']}:{row['normalized_title']}:{row['normalized_abstract']}|".encode("utf-8"))
            created = row["created_at"]
            if created and (latest_ts is None or created > latest_ts):
                latest_ts = created

        label_dist = dict(sorted(Counter(labels).items()))
        labeled_records = len(labels)
        unlabeled_records = total_records - labeled_records
        duplicate_groups = sum(1 for cnt in content_groups.values() if cnt > 1)
        dataset_version = f"v{total_records}-{hasher.hexdigest()[:8]}"

        return {
            "total_records": total_records,
            "labeled_records": labeled_records,
            "unlabeled_records": unlabeled_records,
            "distinct_labels": len(label_dist),
            "label_distribution": label_dist,
            "average_title_words": round(sum(title_word_counts) / total_records, 1),
            "average_abstract_words": round(sum(abstract_word_counts) / total_records, 1),
            "duplicate_content_groups": duplicate_groups,
            "dataset_version": dataset_version,
            "last_updated_at": latest_ts,
            "eligible_for_supervised_training": False,
            "training_eligibility_reason": "Supervised classifier training is not required; analysis uses TF-IDF, Semantic Embeddings, External Research, and Gemini.",
        }

    def find_duplicate_contents(self) -> List[str]:
        with self.db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT project_title, normalized_title, normalized_abstract
                FROM reference_projects
                """
            ).fetchall()
        counts: Dict[tuple, List[str]] = defaultdict(list)
        for row in rows:
            counts[(row["normalized_title"], row["normalized_abstract"])].append(row["project_title"])
        return [titles[0] for titles in counts.values() if len(titles) > 1]

    def save_analysis(self, report: dict) -> None:
        classification = report.get("classification") or {}
        stats = report["statistics"]
        uniqueness = report["uniqueness"]
        analysis_mode = report.get("analysis_mode", "hybrid")

        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO analysis_history (
                    analysis_id, project_title, project_abstract,
                    uniqueness_indicator, highest_similarity,
                    reference_count, related_count, processing_time_ms,
                    classifier_status, predicted_label, predicted_confidence,
                    analysis_mode, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report["analysis_id"],
                    report["project_title"],
                    report["project_abstract"],
                    uniqueness["uniqueness_indicator"],
                    uniqueness["highest_similarity_percentage"],
                    stats["reference_projects_analyzed"],
                    stats["potentially_related_projects"],
                    stats["processing_time_ms"],
                    classification.get("status", "not_required"),
                    classification.get("predicted_label"),
                    classification.get("confidence_percentage"),
                    analysis_mode,
                    json.dumps(report),
                    report["created_at"],
                ),
            )
            conn.commit()

    def get_latest_history_summary(self) -> Optional[dict]:
        with self.db.get_connection() as conn:
            row = conn.execute(
                """
                SELECT analysis_id, project_title, created_at, uniqueness_indicator, analysis_mode
                FROM analysis_history
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()
        return dict(row) if row else None

    def list_history(
        self,
        search: Optional[str] = None,
        uniqueness_band: Optional[str] = None,
        limit: int = 100,
    ) -> Tuple[int, List[dict]]:
        clauses: List[str] = []
        params: List[object] = []

        if search and search.strip():
            pattern = f"%{search.strip()}%"
            clauses.append("(project_title LIKE ? OR project_abstract LIKE ?)")
            params.extend([pattern, pattern])

        if uniqueness_band == "high":
            clauses.append("uniqueness_indicator >= 75.0")
        elif uniqueness_band == "moderate":
            clauses.append("uniqueness_indicator >= 45.0 AND uniqueness_indicator < 75.0")
        elif uniqueness_band == "low":
            clauses.append("uniqueness_indicator < 45.0")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.db.get_connection() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM analysis_history {where_sql}",
                tuple(params),
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT analysis_id, project_title, created_at, uniqueness_indicator,
                       highest_similarity AS highest_similarity_percentage,
                       reference_count, related_count, classifier_status, predicted_label,
                       analysis_mode
                FROM analysis_history
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                tuple(params + [limit]),
            ).fetchall()

        return int(total_row["cnt"]) if total_row else 0, [dict(row) for row in rows]

    def get_history_report(self, analysis_id: str) -> Optional[dict]:
        with self.db.get_connection() as conn:
            row = conn.execute(
                "SELECT report_json FROM analysis_history WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row["report_json"])

    def delete_history_item(self, analysis_id: str) -> bool:
        with self.db.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM analysis_history WHERE analysis_id = ?",
                (analysis_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    # --- Embedding Cache Operations ---

    def get_cached_embeddings(self, model_name: str) -> Dict[str, Tuple[str, int, bytes]]:
        """Return {project_id: (content_hash, embedding_dim, embedding_blob)} for model_name."""
        with self.db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT project_id, content_hash, embedding_dim, embedding_blob
                FROM project_embeddings
                WHERE model_name = ?
                """,
                (model_name,),
            ).fetchall()
        return {
            row["project_id"]: (row["content_hash"], int(row["embedding_dim"]), bytes(row["embedding_blob"]))
            for row in rows
        }

    def upsert_embeddings(self, items: List[Tuple[str, str, str, int, bytes]]) -> None:
        """Persist computed embeddings: [(project_id, model_name, content_hash, dim, blob)]."""
        if not items:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self.db.get_connection() as conn:
            for project_id, model_name, content_hash, dim, blob in items:
                conn.execute(
                    """
                    INSERT INTO project_embeddings (
                        project_id, model_name, content_hash, embedding_dim, embedding_blob, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_id, model_name) DO UPDATE SET
                        content_hash = excluded.content_hash,
                        embedding_dim = excluded.embedding_dim,
                        embedding_blob = excluded.embedding_blob,
                        updated_at = excluded.updated_at
                    """,
                    (project_id, model_name, content_hash, dim, blob, now),
                )
            conn.commit()

    def count_cached_embeddings(self, model_name: str) -> int:
        with self.db.get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM project_embeddings WHERE model_name = ?",
                (model_name,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    # --- External Publications & Research Query Cache ---

    def upsert_external_publications(self, publications: List[dict]) -> int:
        """Store deduplicated external scholarly records without duplicates. Returns count saved."""
        if not publications:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        saved = 0
        with self.db.get_connection() as conn:
            for pub in publications:
                canonical_key = pub["canonical_key"]
                conn.execute(
                    """
                    INSERT INTO external_publications (
                        canonical_key, doi, provider_id, source_provider, source_type,
                        title, normalized_title, abstract, authors_json,
                        publication_year, publication_date, url, metadata_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(canonical_key) DO UPDATE SET
                        doi = COALESCE(excluded.doi, external_publications.doi),
                        abstract = COALESCE(excluded.abstract, external_publications.abstract),
                        url = COALESCE(excluded.url, external_publications.url),
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        canonical_key,
                        pub.get("doi"),
                        pub["provider_id"],
                        pub["source_provider"],
                        "publication",
                        pub["title"],
                        normalize_text(pub["title"]),
                        pub.get("abstract"),
                        json.dumps(pub.get("authors", [])),
                        pub.get("publication_year"),
                        pub.get("publication_date"),
                        pub.get("url"),
                        json.dumps(pub.get("metadata", {})),
                        now,
                        now,
                    ),
                )
                saved += 1
            conn.commit()
        return saved

    def count_external_publications(self) -> int:
        with self.db.get_connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM external_publications").fetchone()
        return int(row["cnt"]) if row else 0

    def get_cached_research_query(self, cache_key: str) -> Optional[dict]:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.get_connection() as conn:
            row = conn.execute(
                """
                SELECT response_json, expires_at
                FROM research_query_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if not row:
            return None
        if row["expires_at"] <= now:
            return None
        return json.loads(row["response_json"])

    def save_cached_research_query(
        self,
        cache_key: str,
        query_text: str,
        providers_key: str,
        response_payload: dict,
        ttl_seconds: int,
    ) -> None:
        now_dt = datetime.now(timezone.utc)
        expires_dt = datetime.fromtimestamp(now_dt.timestamp() + max(60, ttl_seconds), tz=timezone.utc)
        with self.db.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO research_query_cache (
                    cache_key, query_text, providers_key, response_json, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    response_json = excluded.response_json,
                    expires_at = excluded.expires_at,
                    created_at = excluded.created_at
                """,
                (
                    cache_key,
                    query_text,
                    providers_key,
                    json.dumps(response_payload),
                    expires_dt.isoformat(),
                    now_dt.isoformat(),
                ),
            )
            conn.commit()

    def count_research_cache_entries(self) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.db.get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM research_query_cache WHERE expires_at > ?",
                (now,),
            ).fetchone()
        return int(row["cnt"]) if row else 0
