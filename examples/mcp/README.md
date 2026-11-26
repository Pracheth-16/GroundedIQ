# MCP client configuration

GroundedIQ's MCP server speaks the **stdio** transport. Any MCP client that can launch a
local command can use it. The server reads `.env` and `sources.toml` from its working
directory, so the command must run from the repository root; `uv --directory <repo>`
does exactly that.

## Claude Desktop

Merge `claude_desktop_config.json` into Claude Desktop's config file
(Settings → Developer → Edit Config), replacing `/ABSOLUTE/PATH/TO/GroundedIQ` with the
absolute path of your clone. `uv` must be on the PATH that Claude Desktop sees; if it is
not, use the absolute path to `uv` (for example the output of `which uv`).

Restart Claude Desktop; the `groundediq` server should list three read-only tools:
`search_knowledge_base`, `get_source`, `list_sources`.

## Any other client / manual check

```bash
uv run groundediq-mcp        # waits for JSON-RPC on stdin; logs go to stderr
```

The integration test `tests/integration/test_mcp.py` launches the server exactly this way
(as `python -m groundediq.mcp_server`) and drives it with the official SDK client.

## MCP Inspector (optional)

```bash
npx @modelcontextprotocol/inspector uv --directory "$(pwd)" run groundediq-mcp
```
