# FilingDelta tool for ADK

Cited JSON cards on what changed in a company's latest SEC filing and
in central-bank decisions, for ADK agents. 36 companies, 22 central
banks. Cards cost $0.05 in USDC on Base. Every card type has a free
sample. Not investment advice.

## Quick start

```python
from google.adk.agents import LlmAgent
from google.adk_community.tools.filingdelta import filingdelta_toolset

root_agent = LlmAgent(
    model="gemini-flash-latest",
    name="filing_researcher",
    instruction="Answer what changed in a company's latest SEC filing, with citations.",
    tools=[filingdelta_toolset()],
)
```

Ask it: what changed in Nvidia's latest 10-Q? The agent calls
`sample_delta` for a free sample, or `get_filing_delta` for the full
paid card.

## Free tools (no key, no payment)

`list_filers`, `search_coverage`, `whats_new`, `sample_delta`,
`sample_policy`, `sample_macro`, `sample_cpi`, `request_data`.
These are the default. An agent works with no setup.

## Paid tools ($0.05 per card)

`get_filing_delta`, `get_policy`, `get_macro`, `get_cpi`,
`get_bundle`, `get_guidance`, `get_insider`, `get_window`,
`get_saydo`. Bundles: SEMIS $0.30, CENTRALBANKS $0.20, BRICS $0.20,
AI $0.25, SPORTS $0.20.

Two ways to pay. Buy a credit key at https://filingdelta.xyz/buy
($5 for 100 cards, $20 for 450 cards) and set it as
`FILINGDELTA_API_KEY`, or pass it to `filingdelta_toolset` as
`api_key`. Or pay per card with x402: an unpaid call returns a
PaymentRequired object, and the caller retries with a PaymentPayload.
Without a key and without payment, a paid tool returns an error
carrying the PaymentRequired object. It does not charge anything.

Expose paid tools by passing them in `tool_filter`:

```python
from google.adk_community.tools.filingdelta.filingdelta import (
    FREE_TOOLS,
    PAID_TOOLS,
    filingdelta_toolset,
)

tools = [filingdelta_toolset(tool_filter=FREE_TOOLS + PAID_TOOLS)]
```

## Links

- Catalog: https://filingdelta.xyz/catalog
- Docs and llms.txt: https://filingdelta.xyz/docs and https://filingdelta.xyz/llms.txt
- Buy credits: https://filingdelta.xyz/buy
- MCP server: https://filingdelta.xyz/mcp (Official MCP Registry: xyz.filingdelta/filingdelta)
- x402 manifest: https://filingdelta.xyz/.well-known/x402
