# Benchmark Runbook (Agent Prompt)

Give this file to a coding agent, or follow it yourself, to measure the `PDL::ML` and `PDL::IO` distributions on several computers and write a report. [README.md](README.md) says what each script measures.

## Rules

1. **Measure everything that is reported.** Every number comes from an actual run, and no metric cell is left empty. If a device cannot produce a metric, leave the device out of that table and say what is missing below it.

2. **Leave running services alone.** Do not stop or restart a model server that others use without permission. If one has to be paused, make sure that it is started again even if the connection is lost.

3. **Do not publish without permission.** No pushes, pull requests, or CPAN uploads. Never print API keys or tokens.

4. **Repeat before comparing quality.** One try per task is too noisy to rank servers. Use at least 12, with the same seeds and the same number of requests at once.

5. **Say how it was measured.** Give the versions, the engine or model file, the settings, and how many runs there were.

## Report Style

- **Name hardware, not computers:** `<arch> <target> (<backend>:<index>, <version>)`, such as `aarch64 sm_110a (cuda:0, cu13)`, `arm64 M4 (mps:0, metal3)`, or `x86_64 gfx1103 (rocm:0, rocm6.4)`. No host names and no IP addresses.

- **One row per compute device.** Do not merge a CPU with the GPU beside it. For identical computers, include one, in its fastest power mode.

- **Metrics, not verdicts.** Do not call a benchmark successful or unsuccessful.

- **A separate table for each inference engine,** with the fastest mean writing speed first.

- **Write "ndarray",** not "tensor", and give the LibTorch version string, such as `2.12.1+cu130`.

- **Use decimal gigabytes** (`bytes / 1e9`) for model and engine sizes.

## Sections

| Section | Benchmark | Metrics | Script |
| :--- | :--- | :--- | :--- |
| 1 | Matrix multiplication by type: `256×2048`, `f32 / f16 / bf16`, 100 runs | LibTorch version, bytes per element, `GFLOP/s`, `max_abs` and `rel_l2` against `f32` | `bench-libtorch-gemm.pl` |
| 2 | Matrix multiplication by size: `N = 64..1024`, `f32` | `GFLOP/s` at each size | `bench-libtorch-gemm.pl` |
| 3 | Data kept on the device or copied for each run: `256×2048`, `f32` | `GFLOP/s` for both, and their ratio | `bench-libtorch-gemm.pl` |
| 4 | ONNX Runtime latency: identity model, CPU, 500 runs | `run()` and `run_dlpack()`: `p50 / p95 / p99` in `ms` | `bench-onnx-latency.pl` |
| 5 | Language model answers: `google/gemma-4-E4B-it`, temperature 0, seed 42, 32 tokens, thinking off | For each question: prompt tokens, time to first token, reading and writing `tok/s`, `ms/tok`. Also mean writing `tok/s`, load time, size, and the answers | `bench_edgellm_cpp.sh`, `bench_edgellm_perl.pl` |
| 6 | LoRA checkpoint: `1024×1024`, rank 16, alpha 32 | `save()` and `load()` in `ms`, file size, largest difference after loading | `bench-lora-roundtrip.pl` |
| 7 | DLPack: 1, 16, and 256 MB | Zero-copy and copy in `ms`, memory growth over 10,000 exports, 50 forked processes | `bench-dlpack-handoff.pl` |
| 8 | Safetensors: 100 MB | Writing and reading in `MB/s` and `s`, memory growth | `bench-safetensors.pl` |
| 9 | Low-precision types in Safetensors, with `upcast_float => 0` | Bits that differ after a round trip of `f32`, `f16`, `bf16`, `fp8_e4m3`, and `bool`, and whether `PDL_IND` is refused | |
| 10 | Serving a coding model over the OpenAI chat API | Time to first token, reading and writing `tok/s` at about `500`, `11k`, `45k`, and `108k` prompt tokens, a follow-up question, two `12k` requests at once, and Perl tasks with 12 tries each | `bench-openai-server.py`, `check-concurrent-requests.pl` |

For an Edge-LLM server, also run `soak-edgellm-scheduler.pl` and `bench-edgellm-reuse.pl`.

### Questions for Section 5

1. *What was the name of the 44th president of the United States?* (Barack Obama)

2. *What is the capital of Japan?* (Tokyo)

3. *Why is the sky blue?* (Rayleigh scattering)

4. *What is 17 \* 23?* (391, or the first steps of the calculation if 32 tokens are too few)

## Steps

1. Note the hardware, the power mode, and the versions of the drivers, libraries, and distributions for each device. Check that enough memory is free, and what else is running.

2. Run each script twice before recording, so that files are cached and kernels are compiled. Then record the results together with the command that gave them.

3. Write the report in Markdown, in the order of the sections above.

4. Check it:

```bash
bash check-report.sh report.md my-hostname other-hostname
```

5. Convert it to HTML and PDF, and look at every page. Tables must fit the page.

## Known Problems

- **A server is fast but writes worse code than the same model elsewhere.** Compare it with another engine that runs the same model file. Then run `bench-openai-server.py` with `--parallel 1`, and `check-concurrent-requests.pl`, to see whether requests disturb each other. Do not publish speed without the quality beside it.

- **TensorRT Edge-LLM 0.12.2 stops serving when its prompt cache is full.** This is [issue 309](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/309). `soak-edgellm-scheduler.pl` shows whether a build has the problem.

- **Prompt reuse measures as zero.** Models with recurrent layers, such as Qwen3.5, can only continue from the end of an earlier prompt or answer. Use a follow-up question or an added tool result. Some chat templates also write earlier answers differently from how the model wrote them, which prevents reuse.

- **Edge-LLM does not find its plugin.** Set `EDGELLM_PLUGIN_PATH` to the `libNvInfer_edgellm_plugin.so` that belongs to the libraries the module was built with.

- **Uncalibrated `INT4` weights change facts.** With `down_proj` layers in uncalibrated 4-bit integers, the model can answer questions wrongly. Say in the report how the weights were made.

- **LibTorch 2.14 and later** need `-std=c++20`.

- **On macOS,** unpack with `tar -m -xzf`, because its `tar` has no `--touch`.
