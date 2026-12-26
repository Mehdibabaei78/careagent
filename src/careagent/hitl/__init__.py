"""Human-in-the-loop approval layer (FR-H1..FR-H12)."""

from careagent.hitl.gateway import ApprovalGateway, EditRefused, Prompter
from careagent.hitl.handoff import FileHandoffStore, HandoffPacket, build_handoff
from careagent.hitl.impact import ImpactEstimator
from careagent.hitl.risk import RiskPolicy
from careagent.hitl.store import (
    AlreadyDecided,
    ApprovalNotFound,
    ApprovalStateError,
    ApprovalStore,
    IllegalTransition,
    StoredApproval,
)
from careagent.hitl.view import render_approval_list, render_approval_request

__all__ = [
    "AlreadyDecided",
    "ApprovalGateway",
    "ApprovalNotFound",
    "ApprovalStateError",
    "ApprovalStore",
    "EditRefused",
    "FileHandoffStore",
    "HandoffPacket",
    "IllegalTransition",
    "ImpactEstimator",
    "Prompter",
    "RiskPolicy",
    "StoredApproval",
    "build_handoff",
    "render_approval_list",
    "render_approval_request",
]
