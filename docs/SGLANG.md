# SGLang kernel tuning handoff

Begin with a correct two-pass implementation and a working autoregressive baseline for the target. The first optimization question is how much wall time a block costs per committed token. Measure this before changing tree width or writing a kernel. [Correctness fixtures and metric definitions](BEST_PRACTICES.md)

## Find the limiting operation

1. Warm both servers and time decode separately from prefill on identical prompts, context lengths, sampling settings and concurrency. Record the GPU, power limits, server revision and engine flags. Alternate the runs when measured differences are small.
2. Annotate draft, tree construction, verify, acceptance and cache commit in a short profiler trace. Look for gaps between GPU operations before optimizing the longest kernel. Common places to inspect are host reads of a one-element tensor, Python construction of branch indices, and allocating variable-size scratch buffers each block.
3. Change one operation at a time. Measure accepted tokens per block, milliseconds per block and end-to-end decode tokens/s together. A wider tree that accepts more tokens can reduce throughput when verification costs grow faster.

## Use CUDA graphs and fused kernels with a correctness fixture

Preallocate buffers for the supported graph shapes. Pass the current tree's parents, positions and mask as live inputs on every replay. Exercise two requests with equal shapes but different trees, then a short ragged request. The second request must use its own mask. Keep drafting scratch state separate from the verifier’s persistent state until commit.

For long contexts, profile cache reads and writes as well as compute. Sparse attention, shared expert routing, reduced precision, or fewer draft loops each changes a different cost. Enable one at a time on the actual GPU and check acceptance and state parity. On hybrid models, roll back recurrent and convolution state together with KV. For a learned tree scorer, profile scoring and parent selection separately and use the head trained for the loaded adapter.

## Qwen3.8-27B reference

The NVFP4 example loads the rank-128 adapter and its matched LiteTree head. Use the request checker to confirm how many of that request’s verification rounds used the learned scores. The earlier FP8 recipe and its 12-prompt comparison use the rank-512 adapter. [Serve with LiteTree](https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/serving/sglang_qwen38/README.md#serve-with-litetree) · [FP8 comparison](https://github.com/NVlabs/SoloSpec/blob/baee614a813117fc24701cdeca544913b941e9fc/serving/sglang_qwen38/README.md#rank-512-validation)
