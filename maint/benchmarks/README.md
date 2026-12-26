# Benchmarks

Scripts for measuring the `PDL::ML` and `PDL::IO` distributions. Each one says at the top what it measures and which arguments it takes. They are not part of the CPAN distribution.

[RUNBOOK.md](RUNBOOK.md) is a prompt for a coding agent, or a guide for people, to run all of them on several computers and write a report. `check-report.sh` checks the report against its style rules.

## Libraries

| Script | Measures |
| :--- | :--- |
| `bench-dlpack-handoff.pl` | Passing ndarrays through DLPack: time, memory, and `fork` |
| `bench-libtorch-gemm.pl` | Matrix multiplication with LibTorch, by type and size |
| `bench-lora-roundtrip.pl` | Saving and loading LoRA checkpoints |
| `bench-onnx-latency.pl` | ONNX Runtime calls |
| `bench-safetensors.pl` | Reading and writing Safetensors files |

## Language models

| Script | Measures |
| :--- | :--- |
| `bench_edgellm_cpp.sh` | TensorRT Edge-LLM with NVIDIA's C++ program |
| `bench_edgellm_perl.pl` | TensorRT Edge-LLM with `PDL::ML::Engine::TensorRT::EdgeLLM` |
| `bench-openai-server.py` | Any server with the OpenAI chat API: speed by prompt size, follow-up questions, two requests at once, and Perl tasks that are run and checked |
| `check-concurrent-requests.pl` | Whether the answer to a request changes when another one runs beside it |
| `bench-edgellm-reuse.pl` | How much of a prompt the `Scheduler` class of `PDL::ML::Engine::TensorRT::EdgeLLM` reuses in typical chats |
| `soak-edgellm-scheduler.pl` | The same class with more conversations than its prompt cache can hold, checking every answer |

To compare two servers for the same model:

```bash
python3 bench-openai-server.py --no-thinking --repeat 12 http://127.0.0.1:8080/v1 model-a
python3 bench-openai-server.py --no-thinking --repeat 12 http://127.0.0.1:8081/v1 model-b
```

## Notes

- One try per coding task is too noisy to rank servers. Use `--repeat 12` or more, and the same `--parallel` for both.

- `bench-openai-server.py` runs the code that the model writes. Use it on a computer where that does not matter.

- Models with recurrent layers, such as Qwen3.5, can only continue from the end of an earlier prompt or answer. Measure reuse with a follow-up question or an added tool result, not by repeating a prompt.

- TensorRT Edge-LLM 0.12.2 can stop serving when its prompt cache is full, because of [issue 309](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues/309). `soak-edgellm-scheduler.pl` shows whether a build has the problem.
