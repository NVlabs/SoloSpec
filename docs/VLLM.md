# vLLM tuning

The first milestone is a one-request two-pass chain with traceable token decisions. Integrate with the target’s existing runner and cache lifecycle. Start with eager execution and a short block; add batching, tree execution and CUDA graphs once the reference agrees.

| Part of the port | Contract to verify |
| --- | --- |
| Scheduler | Track committed prefix length, draft width, speculative slots and the per-request token budget separately. Release speculative slots on EOS, cancellation, preemption or rejection. |
| Draft runner | Enable the adapter only for draft projections. Use the trained mask, block positions and carry representation. Keep tentative KV and recurrent state out of committed request state. |
| Verifier | Disable the adapter and use the target’s sampling settings. A chain is causal. In a tree, a node sees the prefix and its ancestors; siblings at the same depth must be isolated. |
| Commit | Promote the accepted path and the verifier’s correction/bonus token according to the decoding algorithm. Restore rejected recurrent or convolution state as well as KV positions. |
| Batched and captured execution | Test mixed prefix lengths, interleaved requests, variable accepted lengths and replay of two different trees with the same shape. Record first divergence per request. |

## Evidence to collect for a port

Compare reference and port on a short greedy prompt, first-position rejection, a fully accepted block and EOS before the last position. Save proposed and emitted IDs, tree parents, committed lengths and the next target logits from the accepted prefix. Independently re-prefill that prefix to diagnose mask or state errors. For sampled decoding, include repeated-seed distribution checks. Then measure block cost, acceptance and throughput against the tuned AR path on the same hardware. [Reference fixtures](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/docs/BEST_PRACTICES.md)

## Profile a Nemotron-H worker

Use the HTTP completion ID to join a request to its worker trace. For each speculative decode, compare the scorer’s proposed parents with the active rows the verifier consumed and check that its learned callback ran. Count a branch only when two verified nodes share a parent. On the GB200 Lightning example, the 48-token creative-writing request exercises all three. [Run the request and inspect its parents](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/vllm/nemotron-lightning/README.md#trace-a-learned-tree-for-one-request)

The Lightning walkthrough combines two pinned upstream PR revisions and verifies the adapter, head and routing configuration before launch. Check one greedy and one seeded request against the same NVFP4 target. For shared routing, record the chosen expert IDs in each retained MoE layer and confirm every row of a draft block reads the same six. When you change a tree kernel, compare the emitted parents and the committed path as well as the token stream. [Lightning setup and requests](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/vllm/nemotron-lightning/README.md)

Start in the GPU worker’s `spec_decode/solospec` directory on the specific PR revision you are testing. The base worker (#71887) and optimized MoE path (#71888) are open PRs. The learned-tree branch (#71391) is a draft PR. Its published benchmark uses Nemotron Super. The Lightning measurements below come from #71888. Record which features are present before enabling them. [Base integration](https://github.com/vllm-project/vllm/pull/71887) · [Fast path](https://github.com/vllm-project/vllm/pull/71888) · [Learned tree](https://github.com/vllm-project/vllm/pull/71391)

| Change one thing | Evidence to collect |
| --- | --- |
| Apply LoRA on the draft pass | Run the same target prefix with drafting disabled and enabled. Compare verifier logits and fingerprint SSM, convolution and KV state before and after the draft. For a tensor-parallel port, add a check on each shard. |
| Enable block-shared MoE routing | Use a checkpoint trained for that choice. Count distinct experts read per draft layer, measure MoE time, and record committed tokens per block. Check the target path after enabling the backend since a dispatch change can also affect verification. |
| Enable fused read-only Mamba or ReplaySSM | Force a rejection and compare the state after commit with a fresh pass on the accepted tokens. Profile draft and commit separately. Verify the selected kernel on the actual GPU generation. |
| Try NVFP4 draft factors or CUDA graphs | Hold the tree, target precision and request mix fixed. Check kernel selection and bandwidth, then test same-shape requests with different parents. Repeat eager and captured runs on the same device. |
| Switch from a chain to a learned tree | Match the adapter, head format and number of drafts. Instrument the scorer call and the parent buffer delivered to the verifier. The draft PR can fall back to a chain on an invalid tree. Add a per-request counter or trace that branch before claiming every tree used the head. Verify every branch against a causal path. |

For an example of an actual tradeoff, the upstream GB200 Lightning run reported 1,247.8 tokens/s per user at an acceptance length of 7.88 for the stock worker. The combined fast path reached 1,432.3 at 7.46 on its 300-request, concurrency-one GSM8K setup. Those are measurements of that PR’s configuration. Time your checkpoint and compare the same target backend in both arms. [Upstream settings and results](https://github.com/vllm-project/vllm/pull/71888)

## Tests to run on the upstream implementation

On the fast-path PR checkout with its GPU test dependencies installed, start with the draft, Mamba and MoE tests. The tree branch has its own shape and state-dtype requirements. On each supported GPU, test the exact attention backend it chooses for tree verification. [GPU worker tests](https://github.com/vllm-project/vllm/tree/f49c23c6d0d1f20a8776bbb2f7e09f2a7fecb5d8/tests/models/nemotron_h) · [Tree-verification changes](https://github.com/vllm-project/vllm/pull/71391)

```bash
python -m pytest -q -rs tests/models/nemotron_h/test_solospec_draft.py \
  tests/models/nemotron_h/test_solospec_mamba.py \
  tests/models/nemotron_h/test_solospec_moe.py
```

Check the skip summary to confirm the GPU tests ran. Force a mid-block rejection and compare the next SSM and convolution states to a fresh prefill of the accepted path.

For a throughput result, warm both servers and report hardware, model and head digests, engine commit, prompt lengths, completion lengths, concurrency, and sampling settings. Include time to first token and post-prefill throughput. Run a mixed-length batch and cancellation test for any integration that advertises multiple active requests. [Evaluation](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/evaluation/README.md)
