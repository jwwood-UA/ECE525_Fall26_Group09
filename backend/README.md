# Run the backend

From the project root, activate the environment and run any of the example requests below. The backend prints the JSON response to the terminal. To use your own request, pass the path to your JSON file after `--request`.

```bash
conda activate ECE525
python -m backend.main --request backend/example/request/tokenize.json
python -m backend.main --request backend/example/request/predict.json
python -m backend.main --request backend/example/request/logit_lens.json
python -m backend.main --request backend/example/request/attention.json
python -m backend.main --request backend/example/request/patch.json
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
| `patch.json` | Source and target prompts and a token position in each | Baseline predictions and next-token probabilities after copying the source residual state to the target, one layer at a time. |
