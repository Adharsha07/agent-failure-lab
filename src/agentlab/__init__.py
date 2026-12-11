"""agentlab: a small, offline tool-using agent with tests for its failure modes."""

from .agent import Agent
from .checks import CHECKS, Expectation, Finding, run_checks
from .model import FinalAnswer, RuleModel, ScriptedModel, ToolCall
from .tools import Tool, ToolError, ToolRegistry, default_registry
from .trace import Step, Trace

__all__ = [
    "Agent",
    "CHECKS",
    "Expectation",
    "FinalAnswer",
    "Finding",
    "RuleModel",
    "ScriptedModel",
    "Step",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "Trace",
    "default_registry",
    "run_checks",
]

__version__ = "0.1.0"
