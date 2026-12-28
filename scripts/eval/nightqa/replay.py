"""Replay local completions only. Never send a call on a miss."""

import argparse
import asyncio
import logging

import httpx

from .budget import URL, digest
from .corpus import RUNS, read_jsonl, requests
from .run import execute


class Replay:
    mode = "replay"
    halted = False

    def __init__(self, records):
        self.cached = {}
        for r in records:
            if r["mode"] != "live" or r["id"] in self.cached:
                raise ValueError("only disjoint live outputs can be replayed")
            self.cached[r["id"]] = r["calls"]

    def post(self, q, events, url, **kwargs):
        payload = kwargs["json"]
        calls = self.cached[q["id"]]
        if (
            events
            or url != URL
            or len(calls) != 1
            or digest(payload) != calls[0].get("digest")
            or not calls[0].get("completion")
        ):
            events.append({"error": "cache_miss"})
            raise httpx.ConnectError("no exact replay match")
        events.append({"replayed": True, "model": calls[0]["model"]})
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": calls[0]["completion"]},
                    }
                ]
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    replay = Replay(
        r for name in args.runs for r in read_jsonl(RUNS / (name + ".jsonl"))
    )
    batch = [q for q in requests() if q["id"] in replay.cached]
    logging.disable(logging.CRITICAL)
    asyncio.run(execute(batch, RUNS / (args.name + ".jsonl"), replay))


if __name__ == "__main__":
    main()
