# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Trace the learned SoloSpec acceptance callback for one-at-a-time vLLM requests."""

import argparse
from contextlib import ExitStack
from functools import wraps
import json
import os
from pathlib import Path
from unittest.mock import patch


class TraceTreeWorker:
    """Opt-in vLLM worker extension for the pinned Lightning reader."""

    def init_worker_extension(self):
        import torch
        from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadNetwork
        from vllm.v1.worker.gpu.spec_decode.solospec.tree import SoloSpecTreeSpeculator
        from vllm.v1.worker.gpu.spec_decode.tree_utils.acceptor import TreeAcceptor

        path = Path(os.environ["SOLOSPEC_TREE_TRACE"])
        with path.open("a", encoding="utf-8"):
            pass
        score_calls = torch.zeros((), dtype=torch.int64, device="cuda")
        forward = TreeHeadNetwork.forward
        propose = SoloSpecTreeSpeculator.propose
        verify = TreeAcceptor.__call__

        def record(event, batch, **fields):
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"event": event, "requests": list(batch.req_ids), **fields}) + "\n")

        @wraps(forward)
        def counted_forward(network, *args, **kwargs):
            result = forward(network, *args, **kwargs)
            # CUDA graph replay must advance the counter on each scored block.
            score_calls.add_(1)
            return result

        @wraps(propose)
        def traced_propose(speculator, input_batch, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                return propose(speculator, input_batch, *args, **kwargs)
            before = score_calls.item()
            result = propose(speculator, input_batch, *args, **kwargs)
            forwards = score_calls.item() - before
            if forwards:
                record("score", input_batch, forwards=forwards)
            return result

        @wraps(verify)
        def traced(acceptor, logits, input_batch, draft_logits=None):
            if not input_batch.num_draft_tokens or torch.cuda.is_current_stream_capturing():
                return verify(acceptor, logits, input_batch, draft_logits)
            tree = acceptor.tree
            callback = tree.on_accept
            learned = False

            def observe_accept(*args):
                nonlocal learned
                callback(*args)
                learned = True

            attached = getattr(callback, "__func__", None) is SoloSpecTreeSpeculator._on_accept
            if attached:
                tree.on_accept = observe_accept
            try:
                result = verify(acceptor, logits, input_batch, draft_logits)
            finally:
                if attached:
                    tree.on_accept = callback
            parents = tree.parent[0].tolist() if learned else []
            record("verify", input_batch, prefill=bool(input_batch.has_prefill), learned=learned, parents=parents)
            return result

        with ExitStack() as hooks:
            hooks.enter_context(patch.object(TreeHeadNetwork, "forward", counted_forward))
            hooks.enter_context(patch.object(SoloSpecTreeSpeculator, "propose", traced_propose))
            hooks.enter_context(patch.object(TreeAcceptor, "__call__", traced))
            self._solospec_tree_trace = hooks.pop_all()

    def destroy_worker_extension(self):
        self._solospec_tree_trace.close()


def summarize(trace, request_id):
    decode = []
    prefill = 0
    forwards = 0
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if not any(name == request_id or name.startswith(request_id + "-") for name in event["requests"]):
                continue
            if event["event"] == "score":
                forwards += event["forwards"]
            elif event["prefill"]:
                prefill += 1
            else:
                decode.append(event)
    if not decode:
        raise ValueError(f"No speculative decode steps recorded for {request_id} in {trace}.")
    learned = [event["parents"] for event in decode if event["learned"]]
    branches = [parents for parents in learned if len(set(parents[1:])) < len(parents) - 1]
    return {"request_id": request_id, "head_forwards": forwards, "prefill_calls_with_drafts": prefill, "decode_calls": len(decode),
            "learned_calls": len(learned), "branched_calls": len(branches),
            "first_branched_parents": branches[0] if branches else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="Worker JSONL trace.")
    parser.add_argument("--response", type=Path, required=True, help="Saved /v1/completions JSON response.")
    parser.add_argument("--require-branch", action="store_true", help="Fail unless the verifier used a branched learned tree.")
    args = parser.parse_args()
    response = json.loads(args.response.read_text())
    summary = summarize(args.trace, response["id"])
    print(json.dumps(summary, indent=2))
    if args.require_branch and not (summary["head_forwards"] and summary["branched_calls"]):
        raise SystemExit("The trace must contain both a learned scoring pass and a verified branch for this request.")
