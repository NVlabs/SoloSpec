# Evaluation

A token comparison tests decoding correctness. A route trace tests which code produced the tree. A timed workload measures speed. Choose the check that answers your question and record the exact model, adapter, optional head and engine revisions with the result.

| Check | Run it | What to inspect |
| --- | --- | --- |
| Greedy decoding through EOS | [Qwen3.8-27B Fibonacci replay](../docs/PYTORCH.md#reproduce-the-fibonacci-demo) | Compare every emitted token ID and the terminal ID with independent autoregressive decoding. The interactive trace records token arrivals. |
| Verify DiffusionGemma output | [BF16 PyTorch reader](../serving/diffusiongemma/README.md#pytorch) · [NVFP4 SGLang checks](../serving/diffusiongemma/README.md#sglang-on-gb200) | Check greedy token IDs and the terminal ID against AR. Repeat a fixed-seed sample in a fresh decode. |
| Verify Nemotron 3.5 Lightning output | [PyTorch released-pair check](../serving/nemotron_lightning/README.md#run-the-released-pair) · [vLLM requests](../serving/vllm/nemotron-lightning/README.md#validation-on-gb200) | Compare greedy token IDs with AR and inspect the learned tree and its committed path each round. In vLLM, repeat a seeded sample and read accepted and proposed token counts. |
| Reload a trained adapter | [Lightning train and reload](../serving/nemotron_lightning/README.md#train-a-draft-adapter) · [DiffusionGemma train and reload](../serving/diffusiongemma/README.md#train-a-new-adapter-in-pytorch) · [Qwen3.8-27B held-out prompt](../docs/TRAINING.md#reload-and-validate) · [Qwen3-8B example](../train/README.md#decode-and-validate) | Load the saved adapter in a fresh process. Check the base revision and the full greedy sequence. |
| Verify a learned head ran | [Qwen3.8-27B SGLang request checker](../serving/sglang_qwen38/README.md#serve-with-litetree) · [Lightning vLLM worker trace](../serving/vllm/nemotron-lightning/README.md#trace-a-learned-tree-for-one-request) | Match the request ID to the verified trees. Inspect the scorer, parent indices and committed blocks using the fields available in each engine. |
| Compare throughput | [GB200 coding run and settings](../serving/sglang_qwen38/README.md#gb200-coding-benchmark) · [Paper benchmark explorer](https://nvlabs.github.io/SoloSpec/#results) | Record the prompt set, completion lengths, concurrency, time to first token and decode time for both arms. Select the matching target, hardware and precision in the explorer. |

## Comparing two engines

Start with one short prompt and identical prompt IDs. Save the first differing position, prefix, target top logits, stop IDs and committed cache length. Re-prefill that prefix on the target to distinguish tokenization and state errors. At nonzero temperature, compare empirical token frequencies across many independent seeds for a fixed prefix. A repeated seed is useful for reproducing one engine’s execution.

Time both decoders on the same GPU with the same prompt order, token cap and concurrency after warmup. Report total generated tokens with the timing interval. Compute tokens per verification round by dividing the total committed tokens by the total rounds. Include a terminally clipped block at its emitted length. For concurrent requests use elapsed wall time for aggregate throughput. [Correctness fixtures and performance metrics](../docs/BEST_PRACTICES.md)
