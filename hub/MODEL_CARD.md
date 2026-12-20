---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
language:
- en
- ja
tags:
- moe
- sub4
- low-memory
- windows
---

# Qwen4-35B-A3B — Sub4 pack

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) converted to the `.sub4` format of
[Sub4]({{GITHUB_URL}}), an inference engine that runs this 35B MoE model on a Windows PC with **8 GB of RAM and an integrated GPU**.
The model is read from the SSD as it runs; only the experts in use are kept in memory.

**This file only works with Sub4.** It is not a GGUF or safetensors file.

## Files

| File | Size | |
|---|---|---|
| `model.sub4` | 24.13 GiB | Weights, `.sub4` format v3. Every chunk carries a CRC32 checksum that Sub4 checks |
| `tokenizer.json` | 13 MB | From the base model's `tokenizer-compat/` folder, unchanged |

## Use

Get `sub4-win-x64.zip` from the [releases]({{GITHUB_URL}}/releases) or build `sub4.exe` yourself ([Sub4 README]({{GITHUB_URL}}#ビルド)), then:

```powershell
.\sub4.exe run {{HF_REPO}}
```

This downloads the two files (it can be interrupted and resumed), checks their SHA-256, and opens a chat page in the browser.
An OpenAI-compatible API with `tools` support runs at `http://127.0.0.1:8080/v1`.

If you download the files yourself, start Sub4 with `.\sub4.exe serve models\model.sub4`. Keep the two files in one folder, on an NVMe SSD, and not in an NTFS-compressed folder.

## Quantization

The importance of each of the 10,240 experts was measured on 1,000 calibration prompts (code, English, Japanese) on the BF16 model.

- Experts: top 10% 4-bit (Q4_0), middle 30% 3-bit (Q3_0), bottom 60% about 2.2-bit (IQ2_P), all in a Walsh-Hadamard-rotated basis
- Hyper-connections, attention, shared expert, PLE projections: 8-bit (Q8_0)
- Linear attention (GDN), embeddings, LM head, PLE table: 4-bit (Q4_0) with scale search
- Rounding errors in the experts, GDN and LM head are corrected with GPTQ
- The vision tower is not included (text only)

## Measured results

Core i5-1235U, Intel Iris Xe (integrated), 8 GB RAM, NVMe SSD:

| | |
|---|---|
| Memory used | up to 4.2 GiB in total (limit 4.5), of which 1.7 GiB is GPU memory (shared with system RAM) |
| Speed | about 4.2 tok/s (median of 6 prompts x 64 tokens, run twice; range 2.4 to 5.8) |
| Against BF16 | perplexity +1.3%, KL 0.136, same top-1 token 87.0% (48 held-out texts of 1,024 tokens, the same quantized weights run in PyTorch) |

Known issues: quantization still causes some errors, such as stray words in Japanese text and wrong facts.
Discrete GPUs have not been tested.

## License

Apache-2.0, like the base model. The weights are derived from
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B); see the base model's license and model card.
