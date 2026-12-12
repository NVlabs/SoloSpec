# SGLang tuning

Begin with a correct two-pass implementation and a working autoregressive baseline for the target. The first optimization question is how much wall time a block costs per committed token. Measure this before changing tree width or writing a kernel. [Correctness fixtures and metric definitions](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/docs/BEST_PRACTICES.md)

## Find the limiting operation

1. Warm both servers and time decode separately from prefill on identical prompts, context lengths, sampling settings and concurrency. Record the GPU, power limits, server revision and engine flags. Alternate the runs when measured differences are small.
2. Annotate draft, tree construction, verify, acceptance and cache commit in a short profiler trace. Look for gaps between GPU operations before optimizing the longest kernel. Common places to inspect are host reads of a one-element tensor, Python construction of branch indices, and allocating variable-size scratch buffers each block.
3. Change one operation at a time. Measure accepted tokens per block, milliseconds per block and end-to-end decode tokens/s together. A wider tree that accepts more tokens can reduce throughput when verification costs grow faster.

## Use CUDA graphs and fused kernels with a correctness fixture

Preallocate buffers for the supported graph shapes. Pass the current tree's parents, positions and mask as live inputs on every replay. Exercise two requests with equal shapes but different trees, then a short ragged request. The second request must use its own mask. Keep drafting scratch state separate from the verifier’s persistent state until commit.

For long contexts, profile cache reads and writes as well as compute. Sparse attention, shared expert routing, reduced precision, or fewer draft loops each changes a different cost. Enable one at a time on the actual GPU and check acceptance and state parity. On hybrid models, roll back recurrent and convolution state together with KV. For a learned tree scorer, profile scoring and parent selection separately and use the head trained for the loaded adapter.

## Confirm the scorer supplied the verified tree

1. Launch the model’s documented environment. Capture one idle-server greedy request and one sampled request. On the Qwen integration the following commands run from `serving/sglang_qwen38` after the server has started. Use the `run` directory from that launch.

   ```bash
   python3 check_litetree.py --stats run/stats.jsonl --max-new-tokens 32
   python3 check_litetree.py --stats run/stats.jsonl --max-new-tokens 32 --temperature 1 --seed 1234
   ```

2. Run this check at concurrency one. The Qwen patch records the first request ID in a batch. Join the route records to the streaming response by request ID. For each round, compare the source of the verified tree and the number of committed tokens with the emitted block. The last block may be clipped by EOS or the token limit. If the native response exposes `spec_verify_ct`, compare it to the round count. With a coalescing proxy, collect the native scheduler iterations or run the checker directly against the server.
3. Run `python3 test_check_litetree.py` from the same directory. This CPU fixture calls the route validator with a missing record and a stock fallback. The live checker validates the configured provider path for each observed block. The launcher checks the model file hashes before starting the worker. [Checker](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/check_litetree.py) · [Qwen provider and graph warmup](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/litetree_provider.py)

Choose a token whose first occurrence falls inside a multi-token accepted block. Set it as a stop token and request lengths one below, equal to and one above its position. Compare the raw output IDs and finish reason at each limit. This catches a scheduler that clips the block at the token budget after it has already passed a stop. [Qwen block-stop check](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/check_litetree_stops.py)

## Read the profile

| Trace symptom | Experiment | Correctness check |
| --- | --- | --- |
| GPU idle between draft and verify | Add NVTX ranges around scoring, tree selection and dispatch. Look for a device-to-host scalar read or new allocation on that boundary. Preallocate the mask and parent buffers and write their new contents every round. | Replay two trees with the same shape and different parents. Compare branch logits with independent causal paths. |
| Verification time grows with context length | Repeat at short and long context with a fixed tree. Compare attention backend, KV bytes read, and time in the prefix versus branch portion. | Use the same positions, mask and committed prefix on the reference route. Include a ragged batch. |
| Faster draft kernel, unchanged output rate | Record committed tokens and draft, verify, and commit time on the same prompts. Sweep tree width or expert budget one variable at a time. | Check greedy EOS and sampled completion lengths. A smaller expert set can lower acceptance enough to erase a kernel gain. |

Use the Qwen provider as an example of loading a head once and warming it before capture. Its candidate counts, hidden width and embedding key belong to that checkpoint. Derive those dimensions again for each port. [Pinned serving setup](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/README.md#serve-with-litetree)

## Qwen3.8-27B reference

The NVFP4 example loads the rank-128 adapter and its matched LiteTree head. Use the request checker to confirm how many of that request’s verification rounds used the learned scores. The earlier FP8 recipe and its 12-prompt comparison use the rank-512 adapter. [Serve with LiteTree](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/README.md#serve-with-litetree) · [FP8 comparison](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/sglang_qwen38/README.md#rank-512-validation)

## DiffusionGemma reference

Use the public chain or 32-node headless tree and start a second process in AR mode. Compare the raw IDs and stop reasons with a stop token placed before, exactly at, and just after the output cap. For a sliding-window layer, test the oldest visible key in both draft and verify. In a tree, compare the window on each root-to-node path. [Serving checks](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/diffusiongemma/README.md#sglang-on-gb200) · [PyTorch training and reload](https://github.com/NVlabs/SoloSpec/blob/fc6842d219f51e2ef7a1b4d3f200c72bcd12acd5/serving/diffusiongemma/README.md#train-a-new-adapter-in-pytorch)
