"""MetrivaAI Local Agent service layer for local-first authenticated audit execution."""

from __future__ import annotations

from metriva.local_agent.config import LocalAgentConfig
from metriva.local_agent.contracts import (
    AgentAuditSubmitRequest,
    AgentCompareSubmitRequest,
    AgentHealthResponse,
    AgentHeartbeatRequest,
    AgentHeartbeatResponse,
    AgentInspectDatasetRequest,
    AgentInspectModelRequest,
    AgentJobResultResponse,
    AgentJobStatusResponse,
    AgentPairRequest,
    AgentPairResponse,
    AgentVersionResponse,
)
from metriva.local_agent.executor import LocalAgentExecutor
from metriva.local_agent.server import create_local_agent_app, run_local_agent_server

__all__ = [
    "AgentAuditSubmitRequest",
    "AgentCompareSubmitRequest",
    "AgentHealthResponse",
    "AgentHeartbeatRequest",
    "AgentHeartbeatResponse",
    "AgentInspectDatasetRequest",
    "AgentInspectModelRequest",
    "AgentJobResultResponse",
    "AgentJobStatusResponse",
    "AgentPairRequest",
    "AgentPairResponse",
    "AgentVersionResponse",
    "LocalAgentConfig",
    "LocalAgentExecutor",
    "create_local_agent_app",
    "run_local_agent_server",
]
