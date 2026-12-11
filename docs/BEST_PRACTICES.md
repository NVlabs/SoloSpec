# SoloSpec implementation handoff

Start with one adapter, one supported target revision and one short text prompt. The first deliverable is a trace of a single draft/verify cycle that another person can replay. This guide applies to any engine or model family.

## Establish the decoding contract

1. Record the tokenizer and chat template, mask token, block width, adapter projections/rank, carry representation, target precision and sampling settings. Read these from the training and export configuration. Replacing verifier predictions with draft predictions, or changing the block width, changes the drafter’s inputs.
2. Implement a two-pass chain first. Draft positions can attend within their block. The verifier uses the ordinary target weights, positions and causal mask. At every position that survives verification, compare the verifier logits with a reference forward pass over the exact committed prefix.
3. Check the state after an early rejection. For attention, discard speculative KV rows. For a recurrent or hybrid layer, restore the state saved at the block boundary and advance it along the accepted path. Include convolution state. A KV length that looks correct can still leave the next token wrong.
4. Implement the acceptance rule used by the reference. For greedy tests, compare target argmax IDs. For target-sampled verification, draw from the target at the request’s sampling settings and follow a proposed child when it matches. A method using rejection sampling requires its specified acceptance and correction distributions.

## Use a fixture small enough to debug

Exercise a rejection at the first and middle positions, full acceptance, EOS inside the proposal, and a token budget shorter than a block. Record proposal IDs, parent indices for trees, target decisions, emitted IDs and the verified prefix length. Replay the next block. Under sampling, compare distributions over multiple seeds; equal seeds alone do not establish exactness. For a greedy mismatch, inspect the logit margin before attributing a near tie to a cache bug.

## Measure the deployment configuration

Use a tuned autoregressive baseline on the same hardware and target precision. Warm up both paths, fix prompt and output limits, and keep prefill separate. Record target and adapter hashes, tree head if used, engine version, batch/concurrency, and temperature. For each arm report:

| Metric | Calculation |
| --- | --- |
| Tokens committed per verifier call | Total committed decode tokens divided by verifier calls, using the same bonus-token convention in every arm |
| Mean block cost | Timed decode duration divided by verifier calls |
| Decode throughput | Committed tokens divided by timed decode duration |
| Speedup and efficiency | SoloSpec throughput divided by AR throughput; efficiency is that speedup divided by tokens per verifier call |

Compare the same prompts on the same device; repeat close results in alternating order. Check EOS, output lengths, repetition and length-cap hits before interpreting higher acceptance. Keep a trained head paired with its adapter. Publish the actual model and runtime configuration alongside each result.

[Serving reference](../serving/sglang_qwen38/README.md) · [SGLang tuning](SGLANG.md) · [vLLM porting](VLLM.md)
