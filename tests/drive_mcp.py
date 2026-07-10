"""E2E driver: talk to the server over real MCP stdio, like Claude Code does.

Runs a scripted sequence of tool calls and dumps every returned view image
to --outdir so the vision loop can be verified by actually looking at them.
"""

import argparse
import asyncio
import base64
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "..", "main.py")


async def run(outdir: str, steps: list[tuple[str, dict]]) -> None:
    os.makedirs(outdir, exist_ok=True)
    params = StdioServerParameters(command=sys.executable, args=[MAIN])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("TOOLS:", ", ".join(t.name for t in tools.tools))
            for i, (name, args) in enumerate(steps):
                result = await session.call_tool(name, args)
                texts, images = [], 0
                for block in result.content:
                    if block.type == "text":
                        texts.append(block.text)
                    elif block.type == "image":
                        images += 1
                        path = os.path.join(outdir, f"step{i:02d}_{name}.png")
                        with open(path, "wb") as f:
                            f.write(base64.b64decode(block.data))
                print(
                    f"STEP {i} {name}({json.dumps(args)}) -> "
                    f"{images} image(s); {' / '.join(texts)}"
                )
                await asyncio.sleep(0.6)  # let the human watch the window


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", required=True, help="path to a JSON list of [tool, args]")
    ns = ap.parse_args()
    with open(ns.steps) as f:
        steps = [(s[0], s[1]) for s in json.load(f)]
    asyncio.run(run(ns.outdir, steps))
