"""FilingDelta toolset for ADK agents.

Gives an ADK agent FilingDelta's MCP tools through McpToolset.
FilingDelta sells cited JSON cards on what changed in a company's latest
SEC filing (36 companies) and central-bank decisions (22 banks).
Cards cost $0.05 in USDC on Base. Every card type has a free sample.

Free tools need no sign-in and no payment. Paid tools need either an
x402 payment (the MCP server returns a PaymentRequired object and the
caller retries with a PaymentPayload) or a credit key bought at
https://filingdelta.xyz/buy, sent as the X-API-Key header.
The MCP server forwards an X-API-Key header on the MCP connection to
the paid routes. A key placed in tool arguments is not used.

Not investment advice.
"""

import os

from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import (
    StreamableHTTPConnectionParams,
)

MCP_URL = "https://filingdelta.xyz/mcp"

FREE_TOOLS = [
    "list_filers",
    "search_coverage",
    "whats_new",
    "sample_delta",
    "sample_policy",
    "sample_macro",
    "sample_cpi",
    "request_data",
]

PAID_TOOLS = [
    "get_filing_delta",
    "get_policy",
    "get_macro",
    "get_cpi",
    "get_bundle",
    "get_guidance",
    "get_insider",
    "get_window",
    "get_saydo",
]


def filingdelta_toolset(api_key=None, tool_filter=None):
    """Return an McpToolset for the FilingDelta MCP server.

    api_key: a FilingDelta credit key. Read from the FILINGDELTA_API_KEY
    environment variable when not passed. FILINGDELTA_KEY is accepted as
    a fallback name. Without a key, only the free tools work. Paid tools
    return a PaymentRequired object until the caller pays with x402 or
    supplies a key.
    tool_filter: the tool names to expose to the agent. Defaults to the
    eight free tools, so an agent works with no key and no payment.
    Pass PAID_TOOLS names to expose paid tools as well.
    """
    key = api_key or os.getenv("FILINGDELTA_API_KEY") or os.getenv(
        "FILINGDELTA_KEY"
    )
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if key:
        headers["X-API-Key"] = key
    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url=MCP_URL,
            headers=headers,
            timeout=5,
            sse_read_timeout=300,
        ),
        tool_filter=tool_filter if tool_filter is not None else FREE_TOOLS,
    )
