# Transformer Layer Flow, Attention Mechanisms & Q/K/V Projections

## 1. Layer Execution Flow: Does `Layer 0` Repeat Across All Layers?

**Yes — the exact same structure repeats across all 28 layers (`model.layers.0` through `model.layers.27`).**

Think of the hidden state matrix `x` (shape `[seq_len, 1536]`) as a baton passed down a 28-stage pipeline:

* **Layer 0** takes raw token embeddings `x`, executes **Step 1 (RMSNorm) $\rightarrow$ Step 2 (Self-Attention) $\rightarrow$ Step 3 (MLP)**, and outputs an updated `x` `[seq_len, 1536]` enriched with basic syntax and local context.
* **Layer 1** takes Layer 0's output `x`, runs the exact same **Step 1 $\rightarrow$ Step 2 $\rightarrow$ Step 3** code using `model.layers.1.*` weights, and outputs a deeper representation.
* **Layers 2–27** repeat the exact same operations with each layer's respective weights (`model.layers.i.*`), progressively building semantic meaning and factual reasoning.
* **Final Head (After Layer 27):** Applies one final `model.norm` (RMSNorm) and projects back to vocabulary logits using `embed_tokens.weight.T` (`lm_head`) to predict the next token.

### Inside One Transformer Layer (`model.layers.i`)

```text
Input `x` [seq_len, 1536]  (from embed_tokens for Layer 0, or Layer i-1 for Layer i)
  │
  ├──► Step 1: input_layernorm (RMSNorm) ──► `x_normed` [seq_len, 1536]
  │
  ├──► Step 2: Self-Attention Block
  │      ├── Step 2a: Q, K, V Linear Projections (`q_proj`, `k_proj`, `v_proj`)
  │      ├── Step 2b: RoPE (Rotary Position Embeddings applied to Q and K)
  │      ├── Step 2c: Causal Attention Scores + Softmax + Weighted Value Sum (GQA)
  │      └── Step 2d: Output Projection (`o_proj`) + Residual Add (`x = x + attn_out`)
  │
  └──► Step 3: MLP / Feed-Forward Block
         ├── Step 3a: post_attention_layernorm (RMSNorm)
         ├── Step 3b: SwiGLU (`gate_proj`, `up_proj`, `down_proj`)
         └── Step 3c: Residual Add (`x = x + mlp_out`)
  │
  ▼
Output `x` [seq_len, 1536] ──► Passed directly into `model.layers.{i+1}`
```

---

## 2. Types of Attention Mechanisms

All Transformer attention variants compute how much each token should attend to preceding tokens, differing primarily in **how many Key (`K`) and Value (`V`) heads** they store in VRAM (the KV Cache):

| Attention Type | Head Ratio (`Q : K : V`) | How It Works | Used By |
| :--- | :--- | :--- | :--- |
| **1. MHA** *(Multi-Head Attention)* | **1 : 1 : 1** (e.g., 12 Q, 12 K, 12 V) | Every Query head has its own dedicated Key and Value head. Highest KV cache memory footprint because all 12 K and V vectors are stored per token. | GPT-2, GPT-3, BERT |
| **2. MQA** *(Multi-Query Attention)* | **N : 1 : 1** (e.g., 12 Q, 1 K, 1 V) | All Query heads share **a single** Key and Value head. Reduces KV cache size by $N\times$, at the cost of slight quality degradation. | PaLM, Falcon, StarCoder |
| **3. GQA** *(Grouped-Query Attention)* | **N : G : G** (e.g., **12 Q, 2 K, 2 V**) | **Balanced sweet spot.** Query heads are divided into groups (in `Qwen2.5-1.5B`, **6 Q heads share 1 K/V head**). Cuts KV cache memory by **6×** while retaining MHA accuracy. | **Qwen2.5**, Llama-3, Mistral |
| **4. MLA** *(Multi-Head Latent Attention)* | Compressed Latent KV | Compresses K and V down into a compact low-rank latent vector in VRAM cache and projects them back up on the fly during attention. | DeepSeek-V2 / V3 / V4 |
| **5. Sliding Window & FlashAttention** | Execution / Masking Variants | **Sliding Window** restricts attention to the last $W$ tokens; **FlashAttention** tiles exact GQA/MHA math inside fast on-chip GPU SRAM without materializing the full $N \times N$ score matrix in VRAM. | Mistral, vLLM, FlashInfer |

---

## 3. What Are `Q`, `K`, `V` and What Does "Projection" Mean?

### Layman Example: Searching a Library
Suppose the model is predicting the next word for `"what is the capital of california"`:

* **Query (`Q` — The Search Request):** What the current token is looking for (*"I need a US state capital city"*).
* **Key (`K` — The Book Spine Label):** What each preceding token advertises about itself:
  * `"what"` $\rightarrow$ Key: *"I am an interrogative word"*
  * `"capital"` $\rightarrow$ Key: *"I refer to a primary governing city"*
  * `"california"` $\rightarrow$ Key: *"I am a US state"*
* **Attention Score ($Q \cdot K^T$):** The current token's Query (`Q`) is dot-multiplied against every preceding token's Key (`K`), yielding a low score for `"the"`, a moderate score for `"capital"`, and a **high match score** for `"california"`.
* **Value (`V` — The Content Inside the Book):** Weighted by those match scores, each token delivers its **Value (`V`)** vector (e.g., `"california"` passes along its learned factual features like `"Sacramento, West Coast, state"`), which are summed together to update the current token's representation.

### What "Projection" Means Mathematically
In neural networks, **"projection" simply means multiplying an input vector by a learned weight matrix** ($\text{out} = x \cdot W^T + b$) to transform it into a specialized subspace:

* `x_normed` (`[seq_len, 1536]`) holds a general 1,536-dimensional representation of each token.
* **`q_proj`** (`[1536, 1536]` + bias `[1536]`): Projects `x_normed` into **12 Query heads** ($12 \times 128 = 1536$) tailored for asking context questions.
* **`k_proj`** (`[256, 1536]` + bias `[256]`): Projects `x_normed` down into **2 Key heads** ($2 \times 128 = 256$) tailored for indexing/matching.
* **`v_proj`** (`[256, 1536]` + bias `[256]`): Projects `x_normed` down into **2 Value heads** ($2 \times 128 = 256$) tailored for carrying information forward.
