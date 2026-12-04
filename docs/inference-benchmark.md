# Local LLM Inference Benchmark

## Test Environment

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| CPU | Intel Core i7-8850H |
| CPU Cores / Threads | 6 / 12 |
| System Memory | 15.81 GB |
| GPU | NVIDIA GeForce GTX 1050 Max-Q |
| GPU Memory | 4 GB |
| Model Provider | Ollama 0.40.19 |
| Model | Qwen3:4b |
| Quantization | Q4_K_M |
| Model Format | GGUF |
| Model Size | Approximately 2.5 GB |
| Configured Context Window | 4096 tokens |

## Observed Inference Performance

| Metric | Cold Request | Warm Request |
|---|---:|---:|
| Total Duration | 71.79 s | 20.04 s |
| Model Loading Duration | 14.92 s | 12.56 ms |
| Prompt Evaluation Duration | 721.29 ms | 848.59 ms |
| Generation Duration | 55.06 s | 19.13 s |
| Prompt Tokens | 43 | 23 |
| Completion Tokens | 256 | 77 |
| Total Tokens | 299 | 100 |
| Generation Throughput | 4.65 tokens/s | 4.03 tokens/s |
| Finish Reason | length | stop |

## Key Findings

- Local model serving was successfully validated through the custom asynchronous model provider.
- Hybrid CPU/GPU inference was observed.
- Keeping the model loaded significantly reduces model initialization overhead.
- Token usage and inference performance metrics are available through the Ollama API.
- Generation throughput is constrained by the available hardware.

## Response Quality Limitations

During live inference testing, Qwen3 occasionally returned reasoning-like text within the response content despite explicitly disabling thinking mode.

An additional `/no_think` instruction did not reliably eliminate this behavior.

A response normalization layer was introduced to handle explicitly marked reasoning blocks, detect incomplete reasoning, and identify responses truncated by output token limits.

Unmarked reasoning cannot be reliably distinguished from legitimate response content and is therefore preserved.

## Benchmark Limitations

These measurements represent exploratory inference observations rather than a controlled performance benchmark.

The cold and warm requests used different prompts, output token limits, and latency measurement boundaries. Their total execution times should not be interpreted as a direct performance comparison.

Future benchmarking will include repeated requests with identical configurations, latency percentiles, throughput measurements, concurrency testing, and systematic response quality evaluation.