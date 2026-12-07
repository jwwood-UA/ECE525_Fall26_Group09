# Run the backend

From the project root, activate the environment and run any of the example requests below. The backend prints the JSON response to the terminal. To use your own request, pass the path to your JSON file after `--request`.

```bash
conda activate ECE525
python -m backend.main --request backend/example/request/tokenize.json
python -m backend.main --request backend/example/request/predict.json
python -m backend.main --request backend/example/request/logit_lens.json
python -m backend.main --request backend/example/request/attention.json
python -m backend.main --request backend/example/request/attention_flow.json
python -m backend.main --request backend/example/request/patch.json
python -m backend.main --request backend/example/request/patch_detail.json
```

If the model is already cached, run `export HF_HUB_OFFLINE=1` before the request to use it offline.

## Example inputs and outputs

Each JSON file in [backend/example/request/](example/request/) is a CLI input. The file with the same name in [backend/example/response/](example/response/) shows a saved output. For example, [the prediction input](example/request/predict.json) asks what comes after “The capital of France is”. [The saved output](example/response/predict.json) gives `" Paris"` a probability of about 34.6%.

| Example file | Input | Output |
| --- | --- | --- |
| `tokenize.json` | A prompt | The text, ID, and position of each token. |
| `predict.json` | A prompt | The most likely next token and its probability. |
| `logit_lens.json` | A prompt, the number of candidates to return, and a generation limit | Generated text and the top token candidates at each layer and token position. |
| `attention.json` | A prompt and a query token position | Attention weights from that position to each prompt token, for each layer and head. |
| `attention_flow.json` | A prompt | Attention of every position in two measures, for each layer: the weight averaged over heads, and the attention flow (see below). |
| `patch.json` | Source and target prompts and a token position in each | Baseline predictions and next-token probabilities after copying the source residual state to the target, one layer at a time. |
| `patch_detail.json` | The same fields as `patch.json`, plus the `layer` to patch | What happens inside the target run when only that layer is patched. For every layer and token position, it gives the logit-lens top token of the clean and patched runs, and the probability of the source's answer. It also gives how much each residual state changed, and how much information each token reads from each earlier token through attention. |

Every response also includes `compute_seconds`, the time spent computing it, not counting model loading.

## Patch detail fields

`patch_detail` returns only what `patch` does not already include. Arrays are indexed `[layer][position]` unless noted.

| Field | Meaning |
| --- | --- |
| `lens.clean`, `lens.patched` | The logit lens of the unpatched and patched target runs. `token_id` is the top token, `probability` is its probability, and `expected_probability` is the probability of the source's answer. |
| `token_text` | The text of every token ID that appears in `lens`. |
| `divergence` | How much the patch changed each residual state: the size of the difference divided by the size of the clean state. It is 0 before the patched layer and at earlier positions. |
| `attention_flow` (also returned by the `attention_flow` operation, next to `attention_weights`, the weight averaged over heads) | Indexed `[layer][query][key]`, with keys `0` to `query` only. It is the share of information each query position reads from each earlier position in the patched run. Each head's attention weight is multiplied by the size of that token's value vector after the output projection ([Kobayashi et al., 2020](https://arxiv.org/abs/2004.10102)), and each row sums to 1. Unlike raw attention weights, this does not overstate tokens such as the first token that receive a lot of attention but carry little information. |
