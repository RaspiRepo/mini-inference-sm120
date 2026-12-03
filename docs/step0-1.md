# Qwen2.5-1.5B Inference Pipeline: Tokenization, Embedding Lookup & Layer 0 RMSNorm

## 1. Execution Pipeline (Steps 1–6)

1. **Load Model Config, Tokenizer & Weights**
   * Parse `config.json` to extract architecture constants (`hidden_size = 1536`, `rms_norm_eps = 1e-6`, `num_hidden_layers = 28`).
   * Load the BPE tokenizer from `tokenizer.json`.
   * Load `model.safetensors` (`bfloat16`) onto `cuda:0`.

2. **Encode Prompt & Transfer Token IDs to GPU**
   * Tokenize the prompt `"what is the capital of california"` into 6 sub-word tokens (`['what', 'Ġis', 'Ġthe', 'Ġcapital', 'Ġof', 'Ġcalifornia']`) mapped to integer IDs `[12555, 374, 279, 6722, 315, 78857]`.
   * Transfer the IDs to `cuda:0` as an integer index tensor: `tokenid_tensors` (`dtype=torch.long`, shape `[6]`).

3. **Retrieve Embedding Vectors (`Step 0: Embedding Lookup`)**
   * Index `embed_tokens.weight[tokenid_tensors]` (from the `[151936, 1536]` vocabulary table) to gather the 6 rows into `x` (`dtype=torch.bfloat16`, shape `[6, 1536]`).
   * **0 FLOPs** (pure VRAM memory gather). `x` is kept untouched in VRAM as the **residual stream** for later addition.

4. **Cast Input Vectors to `float32` (`Step 1a: Precision Upcast`)**
   * Convert `x` from `bfloat16` to `float32` (`x_fp32`, shape `[6, 1536]`) before squaring and summing across 1,536 elements to avoid mantissa rounding drift.

5. **Compute Mean Square & Inverse RMS (`Step 1b: Magnitude Scaling Factor`)**
   * Square `x_fp32` element-by-element, average across the `1536` hidden dimension (`mean_sq`, shape `[6, 1]`), add `eps = 1e-6`, and compute the reciprocal square root (`inv_rms`, shape `[6, 1]`).

6. **Normalize, Apply Learned Weights & Cast Back (`Step 1c: RMSNorm Output`)**
   * Multiply `x_fp32 * inv_rms` element-by-element with `model.layers.0.input_layernorm.weight` (cast to `float32`), then cast back to `bfloat16` to produce `x_normed` (shape `[6, 1536]`) — verified at `0.0` max error against `torch.nn.functional.rms_norm`.

---

## 2. Mathematical Breakdown (Steps 4–6)

For each token row $t \in \{0, \dots, 5\}$, let $x_t = [x_{t,0}, x_{t,1}, \dots, x_{t,D-1}]$ be its $D = 1536$ values in `float32`, and let $\gamma = [\gamma_0, \gamma_1, \dots, \gamma_{D-1}]$ be `model.layers.0.input_layernorm.weight`.

### Step 5a: Mean Square (`mean_sq`)
Measures the average squared energy across all $1,536$ coordinates of token $t$:

$$\text{mean\_sq}_t = \frac{1}{D} \sum_{d=0}^{D-1} x_{t,d}^2 = \frac{x_{t,0}^2 + x_{t,1}^2 + \dots + x_{t,1535}^2}{1536}$$

* **Shape:** `[6, 1536]` $\rightarrow$ `[6, 1]` (reduces $1,536$ numbers down to $1$ scalar per token).

### Step 5b: Inverse Root Mean Square (`inv_rms`)
Computes the reciprocal of the Root Mean Square magnitude, adding $\epsilon = 10^{-6}$ inside the square root to prevent division by zero if a vector is all zeros:

$$\text{inv\_rms}_t = \frac{1}{\sqrt{\text{mean\_sq}_t + \epsilon}}$$

* **Why reciprocal (`rsqrt`)?** Computing $\frac{1}{\sqrt{\cdot}}$ once per token allows the next step to use fast parallel multiplication instead of $1,536$ costly floating-point divisions.
* **Shape:** `[6, 1]`.

### Step 6: Normalization & Learned Scaling (`x_normed`)
First, multiplying $x_{t,d}$ by $\text{inv\_rms}_t$ forces the vector's root-mean-square magnitude to $1.0$ (preventing activations from exploding or vanishing across 28 layers). Second, multiplying by the learned weight vector $\gamma_d$ restores per-dimension feature importance learned during pretraining:

$$\hat{x}_{t,d} = \left( x_{t,d} \cdot \text{inv\_rms}_t \right) \cdot \gamma_d \quad \text{for } d = 0, \dots, 1535$$

* **Shape:** `[6, 1536]` $\odot$ `[6, 1]` $\odot$ `[1536]` $\rightarrow$ `[6, 1536]` (cast back to `bfloat16`).
