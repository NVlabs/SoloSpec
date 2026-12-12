# Best practices

Start with one adapter, one supported target revision and one short text prompt. The first deliverable is a trace of a single draft/verify cycle that another person can replay. This guide applies to any engine or model family.

## Establish the decoding contract

1. Record the tokenizer and chat template, mask token, block width, adapter projections/rank, carry representation, target precision and sampling settings. Read these from the training and export configuration. Replacing verifier predictions with draft predictions, or changing the block width, changes the drafter’s inputs.
2. Implement a two-pass chain first. Draft positions can attend within their block. The verifier uses the ordinary target weights, positions and causal mask. At every position that survives verification, compare the verifier logits with a reference forward pass over the exact committed prefix.
3. Check the state after an early rejection. For attention, discard speculative KV rows. For a recurrent or hybrid layer, restore the state saved at the block boundary and advance it along the accepted path. Include convolution state. A KV length that looks correct can still leave the next token wrong.
4. Implement the acceptance rule used by the reference. For greedy tests, compare target argmax IDs. For target-sampled verification, draw from the target at the request’s sampling settings and follow a proposed child when it matches. A method using rejection sampling requires its specified acceptance and correction distributions.

## Use a fixture small enough to debug

Exercise a rejection at the first and middle positions, full acceptance, EOS inside the proposal, and a token budget shorter than a block. Record proposal IDs, parent indices for trees, target decisions, emitted IDs and the verified prefix length. Replay the next block. Under sampling, compare distributions over multiple seeds; equal seeds alone do not establish exactness. For a greedy mismatch, inspect the logit margin before attributing a near tie to a cache bug.

When greedy IDs first differ, save the common prefix and the top two verifier logits from each engine path. Force that prefix through a fresh prefill, a one-token decode and a block verify. A change in token ranking on the frozen target narrows the investigation to how that target was executed. For sampled decoding, rerun the same seed before and after an unrelated request to detect reliance on process-wide random state.

## Replay a branch before optimizing it

Construct this test in the engine you are porting. Use one verified prefix and a five-node tree. Use the pending root A and give it two children, B and C. D follows B and E follows C. Check D’s verifier logits against a fresh forward pass on `prefix + A B D` and E’s on `prefix + A C E`. Mutate the token at B and rerun E. E’s logits should agree within the reference precision. This exercises the path mask, position IDs, and branch-local state together.

| Force this event | Inspect on the next step |
| --- | --- |
| The verifier chooses C while the first candidate is B | Only the path through C is eligible to commit. Check logical positions and the physical KV slots for that path. |
| A rejection after the first recurrent layer update | Re-prefill the accepted prefix and compare its next logits. For hybrid targets also compare the SSM and convolution state at the boundary. |
| A full block followed by EOS, then a one-token budget | Record the terminal ID separately if the text API strips it. Count each emitted ID once and enforce the budget before returning the final block. |
| Two same-shaped requests with different branch parents | Swap batch order and repeat in eager and captured execution. Each request should see its own tree mask, positions, carry and sampling state. |

Log a stable request ID, round number, parent indices, proposed IDs, accepted path, emitted IDs, stop reason and verification backend. Record the loaded head digest at startup. For every verification round, record which scorer produced the tree and which parent indices reached the verifier. Treat a missing round or fallback as a failed learned-tree check. In the Qwen reference, the launcher verifies the weights and the live checker validates the configured provider path for each streamed block at concurrency one. [PyTorch per-path verifier](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/pytorch/solospec/litetree_replay.py) · [Serving trace check](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/check_litetree.py)

## Changing models

Read the draft-only projection names and carry source from the export. Match the tokenizer, vocabulary, mask token, block width, and stopping set to the base revision. For a diffusion-trained target, establish whether the reference verifies causally or performs native denoising before selecting your baseline. For a hybrid target, include all recurrent states in the equality check. If a draft pass uses shared experts, compare its expert indices and accepted length with the adapter’s trained routing rule while keeping the verifier’s ordinary routing intact.

For DiffusionGemma, include a held-out prompt longer than the sliding attention window and check the tokens at its boundary. The Lightning example rebuilds each candidate path with the frozen verifier, so a port can compare its accepted tokens and tree parents with a short, inspectable reference. [DiffusionGemma PyTorch](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/diffusiongemma/README.md#pytorch) · [Lightning PyTorch](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/nemotron_lightning/README.md#run-the-released-pair)

## Measure the deployment configuration

Use a tuned autoregressive baseline on the same hardware and target precision. Warm up both paths, fix prompt and output limits, and keep prefill separate. Record target and adapter hashes, tree head if used, engine version, batch/concurrency, and temperature. For each arm report:

| Metric | Calculation |
| --- | --- |
| Tokens committed per verifier call | Total committed decode tokens divided by verifier calls, using the same bonus-token convention in every arm |
| Mean block cost | Timed decode duration divided by verifier calls |
| Decode throughput | Committed tokens divided by timed decode duration |
| Speedup and efficiency | Divide SoloSpec throughput by AR throughput. Divide that speedup by tokens per verifier call for efficiency. |

Compare the same prompts on the same device; repeat close results in alternating order. Check EOS, output lengths, repetition and length-cap hits before interpreting higher acceptance. Keep a trained head paired with its adapter. Publish the actual model and runtime configuration alongside each result.

[Serving reference](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/README.md) · [SGLang tuning](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/docs/SGLANG.md) · [vLLM tuning](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/docs/VLLM.md)
