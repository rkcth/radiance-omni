"""radiance-coproc-mcp: Offline CPU-only MCP server & OpenAI tool loop for Radiance coprocessors."""

from .coproc_backend import (
    ALL_TOOL_NAMES,
    CORE_TOOL_NAMES,
    DEFAULT_CLI_BIN,
    DEFAULT_KB_PATH,
    DEFAULT_SKILLPACKS_DIR,
    TOOL_NAME_RE,
    TOOL_SPECS,
    CoprocBackend,
    CoprocBackendError,
    CoprocTimeoutError,
    CoprocValidationError,
    estimate_schema_tokens,
    get_mcp_tools,
    get_tool_specs,
)
from .mcp_server import McpStdioServer
from .openai_tool_loop import (
    DOMAIN_TO_OMNI_TOOLS,
    chat_completions_request,
    get_openai_tools,
    merge_with_client_tools,
    resolve_tool_routing,
    run_with_omni_tools,
)

__all__ = [
    "ALL_TOOL_NAMES",
    "CORE_TOOL_NAMES",
    "DEFAULT_CLI_BIN",
    "DEFAULT_KB_PATH",
    "DEFAULT_SKILLPACKS_DIR",
    "DOMAIN_TO_OMNI_TOOLS",
    "TOOL_NAME_RE",
    "TOOL_SPECS",
    "CoprocBackend",
    "CoprocBackendError",
    "CoprocTimeoutError",
    "CoprocValidationError",
    "McpStdioServer",
    "chat_completions_request",
    "estimate_schema_tokens",
    "get_mcp_tools",
    "get_openai_tools",
    "get_tool_specs",
    "merge_with_client_tools",
    "resolve_tool_routing",
    "run_with_omni_tools",
]
