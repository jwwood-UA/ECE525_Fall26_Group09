# How Does a Transformer Predict the Next Token? From the Residual Stream to Causal Intervention

## 1. The Decoder-Only Transformer

Most generative large language models use a decoder-only Transformer. Given a sequence of tokens, the model assigns a probability to each possible next token. To generate text, it appends the selected token to the sequence and predicts again.

The **tokenizer** turns text into a sequence of vocabulary IDs, one per token. A single word can occupy several positions in this sequence.

The **input embedding** maps each ID to a vector. The same token has the same embedding wherever it occurs. To distinguish word order, the model also needs information about position. Some architectures add a position vector to each embedding. Others encode relative position when computing attention. [Vaswani et al., *Attention Is All You Need*, §3.5](https://arxiv.org/abs/1706.03762) · [Su et al., *RoFormer*](https://arxiv.org/abs/2104.09864)

A stack of **Transformer blocks** processes these vectors. Each block receives one vector per position and returns one vector per position. Two modules update the vectors inside a block.

**Causal self-attention** lets one position read from another. A head at position $t$ can read from $t$ and from any earlier position. It compares their states with the state at $t$ and uses the resulting weights to combine the content it reads. The model can thus process a whole passage at once while each prediction uses only the prefix ending at its position. [Vaswani et al., *Attention Is All You Need*, §3.2](https://arxiv.org/abs/1706.03762)

The **multilayer perceptron (MLP)** is the block’s feed-forward network. It applies the same nonlinear transformation separately at each position. Its input at that position already includes the update from attention. [Vaswani et al., *Attention Is All You Need*, §3.3](https://arxiv.org/abs/1706.03762)

After the last block, **final normalization** adjusts the scale of each vector. The **unembedding** maps the normalized vector to one score per vocabulary token. These scores are called *logits*. Softmax converts them into probabilities that sum to one.

**The output at position $t$ predicts the token at position $t+1$.** For generation, we use the output at the last position because its prefix covers the whole prompt. How does the vector at that position change between the input embedding and the final prediction?

## 2. What Does the Residual Stream Carry Across Layers?

Follow a single position through the model, say the final token ` is` in `The capital of France is`. Its vector enters the first block. Attention reads across positions and adds an update to this vector. The MLP reads the updated vector and adds its own update. The next block starts with the result. The sequence of states carried forward in this way is the **residual stream** at this position. Elhage et al. use this view to describe how modules communicate through a shared representation. [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html)

Let $h_t$ be the vector entering a block at position $t$. Adding the attention update $a_t$ gives $u_t=h_t+a_t$. The MLP computes its update $m_t$ from this new state, so the block returns $h'_t=u_t+m_t$. Here each update includes any normalization used to compute it. The order matters because the MLP can use information that attention has just brought to this position.

To write to the stream is to **add a vector**. An update can reinforce a direction already present or partly cancel it. A candidate token can therefore gain or lose probability across layers. Each position has its own stream. Attention lets information pass between them. In the comparisons below, the state at a given layer and position is the residual vector there after the block.

## 3. How Does Attention Read Across Positions, and What Does the MLP Do Next?

Consider a head reading from ` France` at the position ` is`. How much weight does it give that position, and what does it read there? The head computes a **query** from the state at ` is`. At every accessible position, it applies two learned projections to the state, one to produce a **key** and one to produce a **value**. The key helps determine the weight. The value is the vector that receives that weight. [Vaswani et al., *Attention Is All You Need*, §3.2](https://arxiv.org/abs/1706.03762)

At position $t$, the head scores each position $s$ by taking the dot product of its query at $t$ with the key at $s$ and dividing by the square root of the key dimension. A causal mask excludes positions with $s\gt t$. Softmax converts the remaining scores to weights $\alpha_{t,s}$. If $v_s$ is the value at position $s$, the head reads the weighted sum

```math
z_t=\sum_{s\leq t}\alpha_{t,s}v_s .
```

If the head at ` is` gives ` France` a weight of 0.6, the term from that position is $0.6\cdot v_{\text{France}}$. The weight tells us the coefficient. The magnitude and direction of $v_{\text{France}}$ determine the vector being scaled. Other heads can give the same position different weights and extract different values there. The output projection combines the heads’ results into the update added to the stream.

**The MLP operates on one position at a time.** It uses the same linear transformations and nonlinear operations at every position to compute an update. At ` is`, its input may already carry information from both ` capital` and ` France`. The MLP can transform this information using just the vector at ` is`. [Vaswani et al., *Attention Is All You Need*, §3.3](https://arxiv.org/abs/1706.03762)

## 4. At Which Layer Can the Logit Lens Read Out a Candidate Token?

To predict the token after `The capital of France is`, the model applies its output head to the state at ` is` after the last block. What would the same head predict from the state at ` is` one block earlier? The **logit lens** applies this question to any layer and position. In the original blog post, nostalgebraist used GPT’s own output head to rank candidate tokens at successive layers. The readout requires no additional training. [*Interpreting GPT: The Logit Lens*](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)

This is one way to ask what information we can recover from an internal state. More generally, **probing** uses a readout chosen for the question at hand. To probe for part of speech, for example, we train a classifier to predict a token’s part of speech from its vector. High accuracy shows that the classifier can recover a signal related to the labels. To tell how much of that accuracy comes from the representation and how much comes from what the classifier learns, Hewitt and Liang introduced control tasks. [*Designing and Interpreting Probes with Control Tasks*](https://aclanthology.org/D19-1275/)

For the logit lens, let $h_{\ell,t}$ be the state at position $t$ after block $\ell$. We apply the same three operations used for the final prediction. Final normalization adjusts the state, the unembedding gives one logit per token, and softmax gives the distribution

```math
p_{\ell,t}=\operatorname{softmax}\left(\operatorname{Unembed}\left(\operatorname{FinalNorm}(h_{\ell,t})\right)\right).
```

Keep the position and the output head fixed, and vary the layer. The model has seen the same prefix at every depth. Suppose ` Paris` enters the top five halfway through the model. We can now ask whether it stays there or loses ground as later blocks update the state. Only the last layer gives the distribution the model actually uses to continue the prompt.

The rankings tell us which tokens the head favors at each layer. Several computations could produce the same rankings, so they do not tell us how the model arrived at its answer. A low early rank is also ambiguous. The final head may be poorly suited to reading an early state. Belrose et al. studied this possibility with the **tuned lens**. It learns an affine transformation for each layer and applies the output head to the transformed state. On the models they studied, its predictions more closely matched the final predictions. The choice of readout can thus change the trajectory we observe. [*Eliciting Latent Predictions from Transformers with the Tuned Lens*](https://arxiv.org/abs/2303.08112)

## 5. What Does a High Attention Weight Explain?

Suppose a head at ` is` gives its largest weight to ` France`. We can say exactly what this means for the head. The value at ` France` receives the largest coefficient in its weighted sum. Does this also make the input token ` France` the most important token for the final prediction? Two questions separate these claims.

**Where did the content come from?** By this layer, the state at ` France` may already carry information from `The capital of`. Information from ` France` may also reach ` is` by another route if a position read it in an earlier layer. A head’s weights identify the positions it reads from directly. Following the information back to the original tokens requires tracing reads across layers. Abnar and Zuidema studied how to trace attention flow as representations mix. [*Quantifying Attention Flow in Transformers*](https://aclanthology.org/2020.acl-main.385/)

**How does the read affect the prediction?** Even within this head, the write depends on the value vector and the output projection as well as the weight. Other heads and MLPs write to the stream, and later blocks can change the ranking again. To establish the effect of the original token on the prediction, we need evidence that connects the two.

Jain and Wallace compared attention weights with gradient-based measures of input importance on several tasks with recurrent encoders. The measures often disagreed. They also found cases in which substantially different weights gave similar predictions. These findings call into question the use of weights as direct measures of input importance. Wiegreffe and Pinter asked what would count as evidence against an attention-based explanation. They argued that the existence of an alternative distribution with a similar output does not by itself rule out an explanatory role for the original weights on a given task. Both studies concern particular models and tasks. For a Transformer, the same distinction matters when we go from describing where a head reads to claiming that a token affected the output. [*Attention is not Explanation*](https://aclanthology.org/N19-1357/) · [*Attention is not not Explanation*](https://aclanthology.org/D19-1002/)

## 6. How Does Activation Patching Change a Prediction?

An attention weight describes a read, and the logit lens gives a ranking. Both come from an ordinary forward pass. What would happen to the prediction if we changed one internal state? **Activation patching** replaces a state in the target computation with a state recorded from a source input. The model parameters, the target text, and the computation up to the patch stay fixed. The remaining modules process the replacement. Meng et al. used a related procedure called causal tracing to test whether restoring particular states could recover a prediction about a factual association. [*Locating and Editing Factual Associations in GPT*](https://arxiv.org/abs/2202.05262)

This project patches **residual vectors**. Take `The capital of France is` as the source and `The capital of Italy is` as the target. Choose a layer, take the source vector at one position, and substitute it for the target vector at a chosen position in that layer. The patch and the readout can be at different positions. For example, we can replace the state at the country name and read the prediction at the final ` is`. A change there tells us that the effect reached the position that predicts the answer.

First identify the top-ranked token for each unmodified prompt. The two tokens can coincide. For each of them, compare its probability at the target’s final position before and after the patch. To compare layers, start each time with the unmodified target and patch a single layer. If the source candidate gains probability, we can attribute that gain to this replacement for this pair of inputs.

The last layer illustrates the limit of this conclusion. Suppose we replace the target state at the final ` is` with the source state at the same position after the last block. The output head now receives exactly the vector it received on the source prompt. It must give the same prediction. This equality follows from the location of the patch and tells us little about where the country–capital association first formed. At an earlier layer, replacing a whole vector can change information about token identity, context, and other features together. To attribute the effect to one feature, head, or path requires more targeted evidence. Zhang and Nanda showed that both the construction of the input pair and the choice of output metric can affect which locations patching identifies. [*Towards Best Practices of Activation Patching in Language Models*](https://arxiv.org/abs/2309.16042)
