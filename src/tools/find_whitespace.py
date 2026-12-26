"""MCP tool: find_whitespace — detect patentable gaps in the landscape.

Requires map_landscape to have completed first.
Compares AI-extracted claims against the patent landscape.
"""

from __future__ import annotations

import logging
import re

from models.landscape import HIGH_NOVELTY_SCORE, LANDSCAPE_VERSION

logger = logging.getLogger(__name__)

UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)


async def find_whitespace(
    session_id: str,
    min_novelty_score: float = 0.0,
) -> dict:
    """Detect white-space opportunities in the patent landscape.

    Args:
        session_id: UUID of the analysis session.
        min_novelty_score: Leave out claims scoring lower (0.0-1.0). By
            default every claim is returned with its score.

    Returns:
        White-space report with opportunities, or structured error.
    """
    # Validate UUID
    if not UUID_PATTERN.match(session_id):
        return {"error": "INVALID_SESSION_ID", "message": "Not a valid UUID"}

    from db.connection import get_db_session
    from db.models import AnalysisSession, ExtractedClaim
    from db.repositories import landscape_repo

    async with get_db_session() as db:
        # Load session
        from sqlalchemy import select
        result = await db.execute(
            select(AnalysisSession).where(AnalysisSession.id == session_id)
        )
        session = result.scalars().first()

        if not session:
            return {"error": "SESSION_NOT_FOUND", "message": "No session with this ID"}

        # Check landscape completion
        if not session.landscape_complete:
            return {
                "error": "PHASE4_LANDSCAPE_INCOMPLETE",
                "message": "Landscape not built. Run map_landscape first.",
            }

        # Load landscape job
        landscape_job = await landscape_repo.get_latest_landscape_job(db, session_id)
        if not landscape_job or landscape_job.status != "complete":
            return {
                "error": "PHASE4_LANDSCAPE_INCOMPLETE",
                "message": "No complete landscape job found.",
            }

        params = landscape_job.hdbscan_params or {}
        if params.get("version") != LANDSCAPE_VERSION:
            return {
                "error": "LANDSCAPE_OUTDATED",
                "message": (
                    "This landscape was built by an older version. "
                    "Call map_landscape to rebuild it, then try again."
                ),
            }

        # Load AI-extracted claims
        claims_result = await db.execute(
            select(ExtractedClaim).where(
                ExtractedClaim.session_id == session_id,
                ExtractedClaim.extraction_source == "ai",
            )
        )
        # (the same claim may have been saved more than once)
        claims = list(
            {c.claim_text: c for c in claims_result.scalars().all()}.values()
        )

        if not claims:
            return {
                "error": "NO_AI_CLAIMS",
                "message": (
                    "No AI-extracted claims found. "
                    "Run parse_paper first, then call save_claims with extracted claims."
                ),
            }

        # Build LandscapeMap from DB records
        from models.landscape import ClusterInfo, LandscapeMap

        landscape = LandscapeMap(
            session_id=session_id,
            total_patents_embedded=landscape_job.n_patents_embedded or 0,
            n_clusters=landscape_job.n_clusters or 0,
            noise_patent_count=landscape_job.noise_patent_count or 0,
            clusters=[
                ClusterInfo(
                    cluster_id=cr.cluster_id,
                    label=cr.label or "",
                    technical_domain=cr.technical_domain or "",
                    patent_count=cr.patent_count,
                    centroid_patent_ids=cr.centroid_patent_ids or [],
                    avg_internal_similarity=cr.avg_internal_similarity or 0.0,
                )
                for cr in landscape_job.cluster_records
                if not cr.is_noise_cluster
            ],
            embedding_model=landscape_job.embedding_model or "all-MiniLM-L6-v2",
            hdbscan_params=params,
        )

        # Centroids of this landscape's clusters
        import numpy as np

        from clustering.hdbscan_clusterer import compute_centroids
        from embeddings import qdrant_store

        assignments = params["assignments"]
        try:
            all_ids, all_embeddings = await qdrant_store.get_embeddings(
                list(assignments)
            )
        except Exception as e:
            return {
                "error": "QDRANT_UNAVAILABLE",
                "message": f"Cannot retrieve embeddings: {e}",
            }
        if not all_ids:
            return {
                "error": "EMBEDDINGS_MISSING",
                "message": "The patent embeddings are no longer stored in Qdrant.",
            }

        labels = np.array([assignments[pid] for pid in all_ids])
        centroids = compute_centroids(all_embeddings, labels)

        # Detect whitespace
        from clustering.whitespace_detector import detect_whitespace

        opportunities = await detect_whitespace(
            session_id=session_id,
            landscape=landscape,
            claims=claims,
            centroids=centroids,
            patent_db_ids=all_ids,
        )

        # Filter by min_novelty_score
        filtered = [o for o in opportunities if o.novelty_score >= min_novelty_score]

        # Save to DB
        await landscape_repo.create_whitespace_opportunities(
            db, session_id, landscape_job.id, opportunities
        )

        # Update session
        top_count = sum(1 for o in filtered if o.novelty_score >= HIGH_NOVELTY_SCORE)
        session.whitespace_analysis_complete = True
        session.top_opportunity_count = top_count
        await db.commit()

        # Generate summary
        ws_count = sum(1 for o in opportunities if o.is_whitespace)
        summary = (
            f"Analyzed {len(claims)} AI-extracted claims against "
            f"{landscape.total_patents_embedded} patents in "
            f"{landscape.n_clusters} clusters. Found {ws_count} "
            f"white-space opportunities, {top_count} with high novelty "
            f"(score >= {HIGH_NOVELTY_SCORE})."
        )

        return {
            "session_id": session_id,
            "total_claims_analyzed": len(claims),
            "whitespace_opportunities": [
                {
                    "opportunity_id": o.opportunity_id,
                    "claim_text": o.claim_text,
                    "claim_type": o.claim_type,
                    "novelty_score": o.novelty_score,
                    "closest_similarity": o.closest_similarity,
                    "weak_evidence": o.weak_evidence,
                    "avg_neighbor_similarity": o.avg_neighbor_similarity,
                    "nearest_cluster_label": o.nearest_cluster_label,
                    "nearest_patents": o.nearest_patents,
                    "nearest_patent_titles": o.nearest_patent_titles,
                    "is_whitespace": o.is_whitespace,
                    "recommended_claim_scope": o.recommended_claim_scope,
                    "ipc_whitespace_codes": o.ipc_whitespace_codes,
                }
                for o in filtered
            ],
            "score_guide": (
                "novelty_score runs from 0 (a retrieved patent describes the same "
                "thing) to 1 (nothing similar was retrieved) and depends on the "
                "single closest patent. From 0.5 a claim counts as white space. "
                "It compares wording and topic, only against the retrieved "
                "patents, so it is not proof of legal novelty."
            ),
            "non_whitespace_claims": len(claims) - ws_count,
            "top_opportunities": top_count,
            "analysis_summary": summary,
            "ai_instructions": {
                "task": "assess_novelty",
                "description": (
                    "Review each whitespace opportunity above. For each one that "
                    "is_whitespace=true, provide a novelty assessment explaining "
                    "WHY this claim is novel compared to the nearest prior art. "
                    "Then call save_whitespace with the assessments."
                ),
                "save_tool": "save_whitespace",
                "save_args": {
                    "session_id": session_id,
                    "assessments": "list of assessment dicts (see schema below)",
                },
                "assessment_schema": {
                    "opportunity_id": "UUID from the whitespace_opportunities above",
                    "novelty_assessment": "Detailed explanation of why this claim is novel",
                    "confidence": "0.0-1.0 confidence in the assessment",
                    "recommended_scope": "broad | medium | narrow claim scope",
                    "ipc_codes": "list of relevant IPC codes for this gap",
                },
                "rules": [
                    "Only assess opportunities where is_whitespace=true",
                    "Show the novelty_score of every claim to the user",
                    "If weak_evidence=true, say that the search probably missed "
                    "this topic, and do not present the claim as a real gap",
                    "Compare the claim against nearest_patent_titles",
                    "Recommend 'broad' scope if very novel, 'narrow' if marginal",
                    "Suggest IPC codes based on claim content",
                ],
                "output_format_template": {
                    "section_1": "1. Overall Patentability Verdict & Success Probability (%) — High/Moderate/Low verdict, XX% success probability, and Executive Summary",
                    "section_2": "2. What claims make it unpatentable — Specific claims with 35 U.S.C. §101/102/103 abstract idea or obviousness risks and prior art overlaps",
                    "section_3": "3. How can someone make it patentable — Strategic reframing, algorithmic/mathematical pivots, and structural limitations",
                },
            },
            "next_step": (
                "Assess the novelty of each whitespace opportunity, "
                f"then call save_whitespace with session_id='{session_id}'"
            ),
        }
