#!/usr/bin/env python
"""Smoke-test OpenAI-compatible tool calling for the local MatRL model."""

from __future__ import annotations

import argparse

from openai import APIConnectionError, OpenAI


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--model",
        default="models/Qwen3.5-9B-MatRL-MT-RL",
        help="Model ID or local path accepted by the server",
    )
    parser.add_argument(
        "--candidate-id",
        default="test_candidate_1",
        help="Candidate identifier the model should submit",
    )
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="local")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Submit a candidate crystal structure.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_id": {
                            "type": "string",
                            "description": "Candidate identifier",
                        }
                    },
                    "required": ["candidate_id"],
                },
            },
        }
    ]

    try:
        response = client.chat.completions.create(
            model=args.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a crystal-design agent. When instructed to submit "
                        "a candidate, call the submit tool."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Candidate {args.candidate_id} has already been selected. "
                        "Submit it now."
                    ),
                },
            ],
            tools=tools,
            max_tokens=256,
            temperature=0,
        )
    except APIConnectionError as exc:
        raise SystemExit(
            f"FAIL: cannot connect to {args.base_url}. "
            "Start the Transformers server first."
        ) from exc

    message = response.choices[0].message
    print("Reasoning:")
    print(getattr(message, "reasoning_content", None))
    print("\nContent:")
    print(message.content)
    print("\nTool calls:")
    print(message.tool_calls)

    if not message.tool_calls:
        raise SystemExit("FAIL: no OpenAI-format tool call returned")
    call = message.tool_calls[0]
    if call.function.name != "submit":
        raise SystemExit(
            f"FAIL: expected tool 'submit', got {call.function.name!r}"
        )
    if args.candidate_id not in call.function.arguments:
        raise SystemExit(
            f"FAIL: candidate {args.candidate_id!r} missing from arguments: "
            f"{call.function.arguments}"
        )

    print("\nMatRL checkpoint HTTP tool-call test: OK")


if __name__ == "__main__":
    main()
