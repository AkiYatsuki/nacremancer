"""Deliver Dreaming Relationship Update Proposals to Relationship Runtime.

This adapter lives outside the Memory boundary: Dreaming only stores neutral
proposals, and this receiver submits them through the existing
``Relationship.apply_proposal`` validate-first/atomic contract. Memory and
Relationship storage are never merged, and accepted results are never written
back into Memory entries.
"""

from __future__ import annotations

from relationship import ProposalRejected, ProposalResult, Relationship


def relationship_context_for(
    relationship: Relationship,
    *,
    target_subject_id: str,
    owner_id: str | None = None,
) -> list[dict]:
    """Plain JSON-friendly snapshot of one relationship record for Dreaming.

    Kept in the runtime adapter so Dreaming/Memory never imports relationship.
    """
    record = relationship.get_record(target_subject_id, owner_id)
    if record is None:
        return []
    state = record.subjective_state
    return [
        {
            "target_subject_id": record.target_subject_id,
            "owner_id": record.owner_id,
            "subjective_state": {
                "familiarity": state.familiarity,
                "affinity": state.affinity,
                "trust": state.trust,
                "comfort": state.comfort,
            },
            "assessments": [
                {
                    "type_id": item.type_id,
                    "status": item.status,
                    "basis": item.basis,
                    "confidence": item.confidence,
                    "evidence_ids": list(item.evidence_ids),
                }
                for item in record.assessments
            ],
            "other_attitude_estimate": (
                None
                if record.other_attitude_estimate is None
                else {
                    "estimate": record.other_attitude_estimate.estimate,
                    "confidence": record.other_attitude_estimate.confidence,
                    "evidence_ids": list(
                        record.other_attitude_estimate.evidence_ids
                    ),
                }
            ),
        }
    ]


class RelationshipProposalReceiver:
    """Receive, stage, accept, or reject Dreaming relationship proposals."""

    def __init__(self, relationship: Relationship, store) -> None:
        self._relationship = relationship
        self._store = store

    def list(
        self,
        *,
        status: str | None = None,
        target_subject_id: str | None = None,
    ) -> list:
        return self._store.list_relationship_proposals(
            status=status, target_subject_id=target_subject_id
        )

    def stage(self, proposal_id: str) -> object:
        """Park a proposal for later review without touching Relationship."""
        proposal = self._require(proposal_id)
        if proposal.status not in ("pending", "staged"):
            raise ValueError(
                f"relationship proposal {proposal_id!r} is {proposal.status!r}"
            )
        return self._store.update_relationship_proposal(
            proposal_id, status="staged"
        )

    def reject(self, proposal_id: str, *, reason: str | None = None) -> object:
        """Reject a proposal; leaves Relationship and Memory untouched."""
        proposal = self._require(proposal_id)
        if proposal.status in ("accepted", "rejected"):
            raise ValueError(
                f"relationship proposal {proposal_id!r} is {proposal.status!r}"
            )
        return self._store.update_relationship_proposal(
            proposal_id, status="rejected", decision_reason=reason
        )

    def accept(self, proposal_id: str) -> ProposalResult:
        """Validate and atomically commit through Relationship Runtime.

        A validation failure raises :class:`ProposalRejected` carrying every
        reason, marks the stored proposal rejected with those reasons, and
        leaves Relationship state untouched.
        """
        proposal = self._require(proposal_id)
        if proposal.status not in ("pending", "staged"):
            raise ValueError(
                f"relationship proposal {proposal_id!r} is {proposal.status!r}"
            )
        contract = proposal.to_relationship_proposal()
        try:
            result = self._relationship.apply_proposal(
                proposal.target_subject_id,
                contract,
                owner_id=proposal.owner_id,
            )
        except ProposalRejected as exc:
            self._store.update_relationship_proposal(
                proposal_id,
                status="rejected",
                decision_reason="; ".join(exc.reasons),
            )
            raise
        self._store.update_relationship_proposal(
            proposal_id,
            status="accepted",
            decision_reason="; ".join(result.changed_fields) or None,
        )
        return result

    def _require(self, proposal_id: str):
        proposal = self._store.get_relationship_proposal(proposal_id)
        if proposal is None:
            raise KeyError(f"unknown relationship proposal {proposal_id!r}")
        return proposal
