# Porting SoloSpec to vLLM

The first milestone is a one-request two-pass chain with traceable token decisions. Integrate with the target’s existing runner and cache lifecycle. Start with eager execution and a short block; add batching, tree execution and CUDA graphs once the reference agrees.

| Part of the port | Contract to verify |
| --- | --- |
| Scheduler | Track committed prefix length, draft width, speculative slots and the per-request token budget separately. Release speculative slots on EOS, cancellation, preemption or rejection. |
| Draft runner | Enable the adapter only for draft projections. Use the trained mask, block positions and carry representation. Keep tentative KV and recurrent state out of committed request state. |
| Verifier | Disable the adapter and use the target’s sampling settings. A chain is causal. In a tree, a node sees the prefix and its ancestors; siblings at the same depth must be isolated. |
| Commit | Promote the accepted path and the verifier’s correction/bonus token according to the decoding algorithm. Restore rejected recurrent or convolution state as well as KV positions. |
| Batched and captured execution | Test mixed prefix lengths, interleaved requests, variable accepted lengths and replay of two different trees with the same shape. Record first divergence per request. |

## Evidence to collect for a port

Compare reference and port on a short greedy prompt, first-position rejection, a fully accepted block and EOS before the last position. Save proposed and emitted IDs, tree parents, committed lengths and the next target logits from the accepted prefix. Independently re-prefill that prefix to diagnose mask or state errors. For sampled decoding, include repeated-seed distribution checks. Then measure block cost, acceptance and throughput against the tuned AR path on the same hardware. [Reference fixtures](BEST_PRACTICES.md)

## Existing implementations

The upstream SoloSpec PR implements self-speculative block drafting for **Nemotron-H** in Model Runner V2. Its companion PR covers shared draft routing, CuTe DSL kernels and ReplaySSM. Use them to study the worker lifecycle and kernel interfaces. A port to Qwen3.8 needs Qwen's own Gated DeltaNet state handling and validation. The available Qwen3.8-27B serving example runs in SGLang. [vLLM integration PR](https://github.com/vllm-project/vllm/pull/71887) · [Kernel PR](https://github.com/vllm-project/vllm/pull/71888) · [vLLM speculative decoding](https://docs.vllm.ai/en/stable/features/spec_decode/) · [Qwen SGLang reference](../serving/sglang_qwen38/README.md)
