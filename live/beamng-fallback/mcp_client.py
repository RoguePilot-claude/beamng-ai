"""Small client for BeamNG's in-game MCP server. Standard library only, loopback only."""

import http.client
import json

PORT = 29292
HOST = "127.0.0.1"  # fixed on purpose: never anything but loopback
PROTOCOL = "2025-06-18"


class McpError(RuntimeError):
    pass


class McpClient:
    def __init__(self, port=PORT, timeout=10.0):
        self.port, self.timeout = port, timeout
        self.conn = None
        self.id = 0
        self.kept_alive = None  # did the server keep the last connection open?
        self.calls = 0

    def post(self, payload, headers=()):
        """POST to /mcp. Retries once if a reused connection had been closed; every
        non-idempotent command is deduplicated in Lua, so that is safe."""
        body = json.dumps(payload, allow_nan=False).encode()
        for attempt in (1, 2):
            if self.conn is None:
                self.conn = http.client.HTTPConnection(HOST, self.port, timeout=self.timeout)
            try:
                self.conn.request("POST", "/mcp", body, {
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream", **dict(headers)})
                # closed here: left to the finalizer, a Ctrl+C that lands there is silently lost
                with self.conn.getresponse() as response:
                    data = response.read()
                    self.kept_alive = not response.will_close
                if response.status >= 300:
                    raise McpError(f"HTTP {response.status} from the MCP server")
                return json.loads(data) if data else None
            except (http.client.HTTPException, ConnectionError):
                self.close()
                if attempt == 2:
                    raise

    def rpc(self, method, params=None):
        self.id += 1
        self.calls += 1
        msg = {"jsonrpc": "2.0", "id": self.id, "method": method}
        if params is not None:
            msg["params"] = params
        reply = self.post(msg)
        if "error" in reply:
            raise McpError(f"{method}: {reply['error']}")
        return reply["result"]

    def initialize(self):
        return self.rpc("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                       "clientInfo": {"name": "driving-ai", "version": "1"}})

    def run_lua(self, code):
        result = self.rpc("tools/call", {"name": "run_lua", "arguments": {"code": code}})
        text = "".join(c.get("text", "") for c in result.get("content", []))
        if result.get("isError"):
            raise McpError(f"run_lua: {text}")
        return text

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def find_server(port=PORT, timeout=10.0):
    """The server moves up a port if one is busy, so try 20 and check the name."""
    last = None
    for p in range(port, port + 20):
        client = McpClient(p, timeout=1.0)
        try:
            info = client.initialize()
            if info.get("serverInfo", {}).get("name") == "beamng-game":
                client.close()
                client.timeout = timeout
                return client, info
        except (OSError, McpError, ValueError, http.client.HTTPException) as e:
            last = e
        client.close()
    raise McpError(f"no BeamNG MCP server on 127.0.0.1:{port}-{port + 19}. Is the game "
                   f"running with the MCP server enabled? ({last!r})")
