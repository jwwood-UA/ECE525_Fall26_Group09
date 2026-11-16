# Logit Lens and Patching

Run commands from the project root with the `ECE525` environment active:

```bash
conda activate ECE525
```

## Logit Lens

### Run

```bash
python backend/logit_lens.py --request backend/logit_request.json --output backend/logit_output.json
```

### Input JSON

```json
{
  "prompt": "The capital of France is",
  "max_new_tokens": 1,
  "model": "gpt2",
  "top_k": 5
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `prompt` | string | Required input text. |
| `model` | string | `gpt2` (default) or `Qwen/Qwen3-0.6B-Base`. |
| `max_new_tokens` | integer | `0` or `1`; default `1`. |
| `top_k` | integer | Candidates per position and block, `1`–`50`; default `5`. |

### Output JSON

Output format example, with one token, one result, and one candidate shown.
The actual arrays contain all tokens, all position/block pairs, and `top_k` candidates.

```json
{
  "schema_version": "1.1",
  "request_id": "51e0905f-4715-4723-9701-03bef9352f32",
  "status": "success",
  "model": "gpt2",
  "method": "logit_lens",
  "is_mock": false,
  "input_text": "The capital of France is",
  "max_new_tokens": 1,
  "top_k": 5,
  "n_layers": 12,
  "context_window": 1024,
  "input_token_count": 5,
  "generated_token_count": 1,
  "generated_text": " the",
  "output_text": "The capital of France is the",
  "stop_reason": "max_new_tokens",
  "tokens": [
    {
      "position": 0,
      "token_id": 464,
      "text": "The",
      "source": "input",
      "generation_step": null
    }
  ],
  "results": [
    {
      "block_index": 0,
      "token_position": 0,
      "target_token_position": 1,
      "generation_step": null,
      "predictions": [
        {
          "token_id": 198,
          "token": "\n",
          "probability": 0.02498384565114975,
          "rank": 1
        }
      ],
      "reference_token": {
        "token_id": 3139,
        "token": " capital",
        "rank": 3157,
        "probability": 3.7891255487920716e-05
      }
    }
  ]
}
```

| Field | Meaning |
| --- | --- |
| `schema_version`, `request_id`, `status`, `is_mock` | Format version, request UUID, success status, and whether data are mocked. |
| `model`, `method`, `input_text`, `max_new_tokens`, `top_k` | Model, method, original prompt, and accepted settings. |
| `n_layers`, `context_window` | Block count and maximum token sequence length. |
| `input_token_count`, `generated_token_count` | Number of input and generated tokens. |
| `generated_text`, `output_text` | Generated text and full decoded sequence. |
| `stop_reason` | `max_new_tokens` or `eos_token`. |
| `tokens[].position`, `token_id`, `text` | 0-based sequence position, vocabulary ID, and single-token text. |
| `tokens[].source`, `generation_step` | `input` or `generated`; generated token index starting at 0, or `null` for input. |
| `results[].block_index`, `token_position` | 0-based block and sequence position. |
| `results[].target_token_position` | Next position (`token_position + 1`), or `null` if absent. |
| `results[].generation_step` | Generated index of the predicted next token, or `null`. |
| `results[].predictions` | Candidates with `token_id`, decoded `token`, full-vocabulary `probability`, and 1-based list `rank`. |
| `results[].reference_token` | Known next token with ID, text, probability, and full-vocabulary rank; `null` at the final position. |

## Patching

### Run

To get actual token positions, save the Prepare input JSON below as
`/tmp/prepare-request.json`, then run:

```bash
python backend/patching.py --request /tmp/prepare-request.json --output /tmp/prepare-output.json
```

Set the two positions in `backend/patching_request.json`, then run:

```bash
python backend/patching.py --request backend/patching_request.json --output backend/patching_output.json
```

### Prepare input JSON

```json
{
  "operation": "prepare",
  "model": "Qwen/Qwen3-0.6B-Base",
  "source_prompt": "The Eiffel Tower is in the city of",
  "target_prompt": "Tiananmen Square is in the city of"
}
```

`model`, `source_prompt`, and `target_prompt` are required. `model` accepts
`gpt2` or `Qwen/Qwen3-0.6B-Base`. The two prompts may have different token counts.

### Prepare output JSON

One token per prompt is shown below. Actual `tokens` arrays contain every input token.

```json
{
  "model": "Qwen/Qwen3-0.6B-Base",
  "n_layers": 28,
  "method": "prepare",
  "source": {
    "prompt": "The Eiffel Tower is in the city of",
    "tokens": [
      {
        "position": 9,
        "token_id": 315,
        "text": " of"
      }
    ],
    "top1": {
      "token_id": 12095,
      "text": " Paris",
      "probability": 0.632689893245697
    }
  },
  "target": {
    "prompt": "Tiananmen Square is in the city of",
    "tokens": [
      {
        "position": 9,
        "token_id": 315,
        "text": " of"
      }
    ],
    "top1": {
      "token_id": 26549,
      "text": " Beijing",
      "probability": 0.501454770565033
    }
  },
  "compute_seconds": 0.6759580000070855
}
```

### Patch input JSON

```json
{
  "operation": "patch",
  "model": "Qwen/Qwen3-0.6B-Base",
  "source_prompt": "The Eiffel Tower is in the city of",
  "target_prompt": "Tiananmen Square is in the city of",
  "source_position": 9,
  "target_position": 9
}
```

`source_position` and `target_position` are required integers. They select the
0-based positions returned by prepare. `operation` defaults to `patch` if omitted.

### Patch output JSON

Output format example, with one token per prompt and one result shown.
The actual output contains all input tokens and one result per block.

```json
{
  "model": "Qwen/Qwen3-0.6B-Base",
  "n_layers": 28,
  "method": "residual_patching",
  "source": {
    "prompt": "The Eiffel Tower is in the city of",
    "tokens": [
      {
        "position": 9,
        "token_id": 315,
        "text": " of"
      }
    ],
    "position": 9,
    "top1": {
      "token_id": 12095,
      "text": " Paris",
      "probability": 0.632689893245697
    }
  },
  "target": {
    "prompt": "Tiananmen Square is in the city of",
    "tokens": [
      {
        "position": 9,
        "token_id": 315,
        "text": " of"
      }
    ],
    "position": 9,
    "top1": {
      "token_id": 26549,
      "text": " Beijing",
      "probability": 0.501454770565033
    }
  },
  "answers": {
    "original": {
      "token_id": 26549,
      "text": " Beijing"
    },
    "expected": {
      "token_id": 12095,
      "text": " Paris"
    },
    "same_token": false
  },
  "baseline": {
    "top1": {
      "token_id": 26549,
      "text": " Beijing",
      "probability": 0.501454770565033
    },
    "original_probability": 0.501454770565033,
    "expected_probability": 7.987899880390614e-05
  },
  "results": [
    {
      "block_index": 0,
      "top1": {
        "token_id": 26549,
        "text": " Beijing",
        "probability": 0.506818950176239
      },
      "original_probability": 0.506818950176239,
      "expected_probability": 8.080835686996579e-05
    }
  ],
  "compute_seconds": 6.308034208952449
}
```

| Field | Meaning |
| --- | --- |
| `model`, `n_layers`, `method` | Model, block count, and `prepare` or `residual_patching`. |
| `source.prompt`, `target.prompt` | Original input text. |
| `source.tokens`, `target.tokens` | Token objects: integer `position`, integer `token_id`, and string `text`. Positions start at 0. |
| `source.position`, `target.position` | Selected positions; patch output only. |
| `source.top1`, `target.top1` | Unpatched next-token prediction: integer `token_id`, string `text`, and numeric `probability`. |
| `answers.original`, `answers.expected` | Fixed target/source baseline top1 IDs and text, respectively. |
| `answers.same_token` | Whether both answer IDs are equal. |
| `baseline` | Unpatched target `top1`, `original_probability`, and `expected_probability`. |
| `results[].block_index` | 0-based block patched in this independent run. |
| `results[].top1` | Final next-token prediction after patching, read at the last target input position. |
| `results[].original_probability`, `expected_probability` | Probabilities of the two fixed answer IDs after patching. |
| `compute_seconds` | Compute wall time in seconds, excluding model loading and JSON I/O. |

All probabilities use full-vocabulary softmax. The two answer probabilities are
not normalized as a pair. Token text may contain a space or only part of a word.
