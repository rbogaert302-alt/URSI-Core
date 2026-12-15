import asyncio
import hashlib
import json
import os
from datetime import datetime, timezone

from anthropic import AsyncAnthropic
from google import genai
from openai import AsyncOpenAI

# Current frontier model IDs across all four providers
MODELS = {
    "gemini": "gemini-4-hydrogen",   # Or "gemini-4-carbon" for maximum reasoning depth
    "grok": "grok-4.7",
    "claude": "claude-sonnet-5-5",   # Or "claude-opus-5-5"
    "chatgpt": "gpt-6.2-sol",        # Or "gpt-6.3-astra"
}


def canonical_record(agent: str, round_num: int, output: str) -> dict:
    """Builds a deterministic canonical JSON execution record with SHA-256 digest."""
    payload = {
        "agent": agent,
        "model": MODELS[agent],
        "round": round_num,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "output": output,
    }
    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    return payload


async def call_gemini(prompt: str) -> str:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = await client.aio.models.generate_content(
        model=MODELS["gemini"],
        contents=prompt,
    )
    return resp.text or ""


async def call_grok(prompt: str) -> str:
    # xAI uses an OpenAI-compatible endpoint
    client = AsyncOpenAI(
        api_key=os.environ["XAI_API_KEY"],
        base_url="https://api.x.ai/v1",
    )
    resp = await client.chat.completions.create(
        model=MODELS["grok"],
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""


async def call_claude(prompt: str) -> str:
    client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    resp = await client.messages.create(
        model=MODELS["claude"],
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


async def call_chatgpt(prompt: str) -> str:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = await client.chat.completions.create(
        model=MODELS["chatgpt"],
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content or ""


async def run_ursi_cycle(objective: str) -> dict:
    """Executes Round 1 (independent proposals) and Round 2 (simultaneous cross-critique)."""
    agents = {
        "gemini": call_gemini,
        "grok": call_grok,
        "claude": call_claude,
        "chatgpt": call_chatgpt,
    }

    # Round 1: Parallel independent generation
    r1_results = await asyncio.gather(
        *(fn(f"URSI Objective:\n{objective}\n\nProvide your rigorous solution.") for fn in agents.values()),
        return_exceptions=True,
    )
    round_1 = {}
    for name, res in zip(agents.keys(), r1_results):
        text = f"ERROR: {res}" if isinstance(res, Exception) else res
        round_1[name] = canonical_record(name, 1, text)

    # Round 2: Simultaneous recursive self-improvement critique across all peers
    peer_digest = "\n\n".join(
        f"--- {name.upper()} ({rec['sha256'][:12]}) ---\n{rec['output']}"
        for name, rec in round_1.items()
    )
    r2_prompt = (
        f"URSI Objective:\n{objective}\n\n"
        f"Peer Proposals from Round 1:\n{peer_digest}\n\n"
        "Critique every peer proposal, identify flaws or blind spots, and synthesize an improved architecture."
    )
    r2_results = await asyncio.gather(
        *(fn(r2_prompt) for fn in agents.values()),
        return_exceptions=True,
    )
    round_2 = {}
    for name, res in zip(agents.keys(), r2_results):
        text = f"ERROR: {res}" if isinstance(res, Exception) else res
        round_2[name] = canonical_record(name, 2, text)

    return {"objective": objective, "round_1": round_1, "round_2": round_2}


if __name__ == "__main__":
    record = asyncio.run(
        run_ursi_cycle("Design a deterministic verification invariant for multi-agent state transitions.")
    )
    with open("ursi_execution_record.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print("Saved ursi_execution_record.json")
