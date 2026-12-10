---
title: Inside A Prediction
emoji: 🐠
colorFrom: blue
colorTo: blue
sdk: gradio
sdk_version: 6.17.3
python_version: "3.13"
app_file: UI/src/app.py
models:
  - openai-community/gpt2
  - Qwen/Qwen3-0.6B-Base
preload_from_hub:
  - openai-community/gpt2 config.json,generation_config.json,merges.txt,model.safetensors,tokenizer.json,tokenizer_config.json,vocab.json 607a30d783dfa663caf39e06633721c8d4cfcd7e
  - Qwen/Qwen3-0.6B-Base config.json,generation_config.json,merges.txt,model.safetensors,tokenizer.json,tokenizer_config.json,vocab.json da87bfb608c14b7cf20ba1ce41287e8de496c0cd
pinned: false
short_description: An interactive teaching tool exploring transformers
---

# Inside a Prediction (ECE525 Course Project - Group09)

Inside a Prediction is an interactive teaching tool that shows how a transformer language model (GPT-2 or Qwen3-0.6B-Base) arrives at its next-token prediction. A guided walkthrough on the home page builds from the model basics to causal experiments, and three live tools let you run the model on your own prompts:

- **Logit lens:** what the model would predict after each block, at every token position, and how the rank of the actual next token changes through the layers.
- **Activation patching:** copy one token's hidden state from a source prompt into a target prompt after each block, to see where the information that decides the answer is located.
- **Attention:** how much each token attends to itself and to earlier tokens in every block; click cells to draw arcs showing how information moves between positions.

Public deployment at https://huggingface.co/spaces/jwwood3/Inside_a_Prediction  
Demo video at https://youtu.be/QWYEXRWx9aI  
Local setup instructions below

**Team:** Yuqi Peng, Jing Shao, Jackson Wood (University of Arizona)

## Screenshots

**Home page:** a guided walkthrough from the model basics to causal intervention, organized into Beginner, Intermediate and Advanced levels.

![Home page](screenshots/home_page.png)

**Logit lens:** the prediction the output head would make from the state after every block, at every token position, with the rank of the actual next token.

![Logit lens](screenshots/logit_lens.png)

**Activation patching:** copy one hidden state from a source prompt into a target prompt after each block and see whether the answer follows.

![Activation patching](screenshots/patching.png)

**Attention:** how much a chosen token attends to itself and each earlier token in every block; click cells to draw the attention arcs.

![Attention](screenshots/attention.png)

## How to Run the App
### 1. Set up the environment

Clone the repository and enter the main directory

```bash
git clone https://github.com/jwwood-UA/ECE525_Fall26_Group09.git
cd ECE525_Fall26_Group09
```

We use Python 3.13 (3.14 also works); other recent versions of Python 3 are likely to work as well.
Create a local python environment using venv or conda, or use a global python installation.

```bash
# conda
conda create -n ECE525 python=3.13 pip -y
conda activate ECE525
```

```bash
# venv bash
python -m venv .venv
source .venv/bin/activate

# venv powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install web server and backend dependencies

```bash
python -m pip install -r UI/requirements.txt
python -m pip install -r backend/requirements.txt
```

The models (GPT-2 and Qwen3-0.6B-Base, about 1.7 GB together) download from Hugging Face the first time each one is used, so the first request for each model takes a while. Once they are cached, you can run offline by setting `HF_HUB_OFFLINE=1` before starting the server.

### 2. Running the Server

Run either command from the project root. For development, with auto-reload when a file changes:

```bash
python UI/src/app.py
```

Or run uvicorn directly, which lets you change settings such as the port with uvicorn's CLI arguments:

```bash
uvicorn --app-dir UI/src app:app
```

Keep a single worker (the default): each worker loads its own copy of the models. About 3 GB of RAM covers both models.

### 3. Using the App

Open a web browser to `http://localhost:8000`. The home page walkthrough opens first; the Logit lens, Patching and Attention tabs run the model live.

### Public deployment

The project is set up as a Hugging Face Space using the configuration block at the top of this README. The Space uses the Gradio SDK only to run `UI/src/app.py` in Python. When the `SPACE_ID` environment variable is set, that file serves the FastAPI app on port 7860; Gradio itself is not used. The Space installs the root `requirements.txt` and downloads both models at their pinned revisions while it builds (`preload_from_hub`).

https://huggingface.co/spaces/jwwood3/Inside_a_Prediction

On any other public host, listen on all interfaces and do not use auto-reload:

```bash
uvicorn --app-dir UI/src app:app --host 0.0.0.0 --port 7860
```

To keep a shared server responsive, prompts are limited to 128 tokens (`MAX_INPUT_TOKENS` in `backend/model.py`), and at most 8 model requests can run or wait at once (`MAX_MODEL_REQUESTS` in `UI/src/app.py`). Further requests get a "server busy" message, while the page itself keeps loading.

## Acknowledgments

### Models

- **GPT-2** (`openai-community/gpt2`, MIT license). Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI.
- **Qwen3-0.6B-Base** (`Qwen/Qwen3-0.6B-Base`, Apache 2.0 license). Qwen Team (2025). [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388.

Both models are downloaded from the [Hugging Face Hub](https://huggingface.co/) at pinned revisions (`backend/model.py`).

### Libraries

- **PyTorch.** Paszke, A., et al. (2019). [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703). NeurIPS 2019.
- **Hugging Face Transformers.** Wolf, T., et al. (2020). [Transformers: State-of-the-Art Natural Language Processing](https://aclanthology.org/2020.emnlp-demos.6/). EMNLP 2020: System Demonstrations.
- **[FastAPI](https://fastapi.tiangolo.com/)**, **[Uvicorn](https://www.uvicorn.org/)** and **[Pydantic](https://docs.pydantic.dev/)** for the web server and request validation.

The frontend is plain HTML, CSS and JavaScript with no third-party libraries.

### Methods and background

The visualizations and explanations build on the following work, also cited on the app's home page:

- Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
- Su, J., et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). arXiv:2104.09864.
- Elhage, N., et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). Transformer Circuits Thread.
- nostalgebraist (2020). [Interpreting GPT: The Logit Lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong.
- Belrose, N., et al. (2023). [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112). arXiv:2303.08112.
- Hewitt, J., & Liang, P. (2019). [Designing and Interpreting Probes with Control Tasks](https://aclanthology.org/D19-1275/). EMNLP-IJCNLP 2019.
- Abnar, S., & Zuidema, W. (2020). [Quantifying Attention Flow in Transformers](https://aclanthology.org/2020.acl-main.385/). ACL 2020.
- Kobayashi, G., Kuribayashi, T., Yokoi, S., & Inui, K. (2020). [Attention is Not Only a Weight: Analyzing Transformers with Vector Norms](https://aclanthology.org/2020.emnlp-main.574/). EMNLP 2020. (The norm-based attention flow measure in `backend/model.py`.)
- Jain, S., & Wallace, B. C. (2019). [Attention is not Explanation](https://aclanthology.org/N19-1357/). NAACL 2019.
- Wiegreffe, S., & Pinter, Y. (2019). [Attention is not not Explanation](https://aclanthology.org/D19-1002/). EMNLP-IJCNLP 2019.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262). NeurIPS 2022.
- Zhang, F., & Nanda, N. (2023). [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042). ICLR 2024.

## Team Contributions

- **Yuqi Peng:** backend: the request dispatcher and CLI, tokenization, next-token prediction, logit lens, attention weights and residual patching for GPT-2 and Qwen3-0.6B-Base, with the request and response examples. Also integrated the walkthrough into the app's home page, linking it to the live demos.
- **Jing Shao:** the home page walkthrough: the teaching content, figures and interactive explanations that take the user from the model basics to activation patching.
- **Jackson Wood:** the web app: FastAPI server, the Logit lens, Patching and Attention pages. Added compute timing and measured latency across the backend versions.