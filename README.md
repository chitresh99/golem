# golem

A decoder-only language model written from scratch in PyTorch, in a single file.

## Quick start

```
uv sync
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv run python src/golem/main.py
```

Or from inside the package folder:

```
cd src/golem
python3 main.py
```

This runs the smoke test at the bottom of `main.py`. Requirements: Python 3.10 or newer and PyTorch (the CPU build).

PyTorch is installed with `uv pip install` from PyTorch's CPU index, so it is not listed in `pyproject.toml`. Running `uv sync` again removes it, and it has to be installed again afterwards.

All runs in this README were on CPU.

## Folder structure

```
golem/
  README.md
  pyproject.toml, uv.lock
  src/golem/
    __init__.py
    main.py        the whole model and the smoke test
```

## Goal

Implement every part of a modern LLM in one file, to learn how each part works and how they fit together.

Training a model was not part of the goal. There is no dataset, no tokenizer, no training loop and no optimizer. The model is only ever run with random weights on random token ids, and the smoke test checks that it runs correctly, not that it learns. Text sampled from it is random.

golem was not written from any one paper or codebase. The section "Where the components come from" lists the paper that introduced each component, for reference.

## What is in the model

| Component | Where in the code | What it does |
|---|---|---|
| Token embedding | `LLM.embed` | Maps each token id to a vector of size `d_model` |
| RMSNorm | `RMSNorm` | Rescales each token's vector to a typical size of about 1 |
| Rotary position embeddings (RoPE) | `build_rope_cache`, `apply_rope` | Encodes position by rotating queries and keys |
| Grouped-query attention (GQA) | `Attention` | Attention with fewer key/value heads than query heads |
| QK-Norm | `Attention.q_norm`, `Attention.k_norm` | RMSNorm on each head's query and key vectors |
| KV cache | `Attention.forward` | Stores past keys and values so generation does not recompute them |
| SwiGLU feed-forward | `SwiGLU` | The per-token MLP, with a gated activation |
| Mixture of experts (MoE) | `MoE` | Optional replacement for the MLP: many SwiGLU experts and a router |
| Pre-norm Transformer block | `Block` | Attention and MLP, each with a norm before it and a residual connection around it |
| Weight tying | `LLM.__init__` | The output layer reuses the token embedding matrix |
| Sampling | `LLM.generate` | Temperature, top-k and top-p sampling with a KV cache |

## Architecture

### Configuration

All sizes come from one dataclass, `Config`. The defaults:

| Field | Default | Meaning |
|---|---|---|
| `vocab_size` | 32000 | Number of token ids |
| `d_model` | 512 | Width of each token's vector |
| `n_layers` | 8 | Number of Transformer blocks |
| `n_heads` | 8 | Query heads per attention layer |
| `n_kv_heads` | 2 | Key/value heads per attention layer |
| `d_ff` | 1408 | Hidden size of each SwiGLU MLP (or of each expert) |
| `max_seq_len` | 2048 | Longest sequence the RoPE cache covers |
| `rope_theta` | 10000.0 | Base of the RoPE frequencies |
| `norm_eps` | 1e-6 | Small constant inside RMSNorm |
| `qk_norm` | True | Whether to apply QK-Norm |
| `tie_embeddings` | True | Whether the output layer shares the embedding matrix |
| `dropout` | 0.0 | Attention dropout during training |
| `n_experts` | 0 | Number of experts; 0 means a dense SwiGLU MLP |
| `top_k` | 2 | Experts used per token when `n_experts > 0` |

`head_dim` is computed as `d_model // n_heads`, which is 64 with the defaults.

### Forward pass, in order

1. Token ids, shape (B, T), go through the embedding, giving (B, T, d_model).
2. The RoPE cos and sin tables are sliced for positions `start_pos` to `start_pos + T`.
3. Each of the `n_layers` blocks runs:
   1. `x = x + Attention(RMSNorm(x))`
   2. `x = x + MLP(RMSNorm(x))`, where the MLP is SwiGLU or MoE
4. A final RMSNorm.
5. The output layer (`lm_head`) gives one score per vocabulary token.
6. With targets, the loss is cross-entropy over all positions. Without targets, only the last position's scores are returned, since only they are needed to pick the next token.

### RMSNorm

```
rms = sqrt(mean(x^2) + eps)
out = (x / rms) * weight
```

Each token's vector is divided by its root mean square, so its overall size stays near 1 no matter how large or small it was. `weight` is a learned scale per dimension, initialized to 1. Unlike LayerNorm, there is no mean subtraction and no bias. The computation runs in float32 and is cast back to the input's type, so it stays stable under lower precision.

### Rotary position embeddings (RoPE)

Attention on its own does not know the order of tokens. RoPE adds position by rotating each query and key vector by an angle that grows with the token's position.

`build_rope_cache` computes one frequency per pair of dimensions, `1 / theta^(2i / head_dim)`, multiplies it by every position up to `max_seq_len`, and stores the cos and sin of the result. `apply_rope` then computes `x * cos + rotate_half(x) * sin`.

`rotate_half` splits the vector into a first half and a second half, so dimension `i` is paired with dimension `i + head_dim/2`. Some implementations pair adjacent dimensions instead (0 with 1, 2 with 3). Both are valid, but the two layouts are not interchangeable when loading pretrained weights.

Because queries and keys are rotated by angles proportional to their positions, the dot product between a query at position m and a key at position n depends only on m minus n. Attention scores therefore depend on how far apart two tokens are. RoPE is applied to queries and keys only, not values, and has no learned parameters.

The cos and sin tables are registered as non-persistent buffers: they move to the GPU with the model but are not trained and not saved in checkpoints.

### Grouped-query attention (GQA)

There are `n_heads` query heads but only `n_kv_heads` key and value heads. The query heads are split into `n_kv_heads` groups of `n_rep = n_heads // n_kv_heads`, and every head in a group uses the same key and value head.

With the defaults (8 query heads, 2 key/value heads), `n_rep` is 4:

| Key/value head | Query heads that use it |
|---|---|
| 0 | 0, 1, 2, 3 |
| 1 | 4, 5, 6, 7 |

This is visible in the layer shapes. `wq` outputs `n_heads * head_dim` values, while `wk` and `wv` output only `n_kv_heads * head_dim`. Before attention, `repeat_interleave` copies each key and value head `n_rep` times, so that the order matches the groups above. Using `repeat` instead would interleave the heads differently.

The purpose is a smaller KV cache: only `n_kv_heads` heads are stored, 4 times fewer than standard multi-head attention with these defaults. Setting `n_kv_heads = n_heads` gives standard multi-head attention, and `n_kv_heads = 1` gives multi-query attention.

### QK-Norm

When `qk_norm` is True, each head's query and key vectors go through their own RMSNorm (over `head_dim`) before RoPE. This keeps the query-key dot products from growing large, which stabilizes training. When False, the norms are `nn.Identity()` and do nothing.

The original QK-Norm paper uses L2 normalization and replaces the 1/sqrt(d) scaling with a learned scale. golem uses RMSNorm with a learned weight per dimension and keeps the usual 1/sqrt(d) scaling inside `scaled_dot_product_attention`.

### KV cache

During generation, the keys and values of past tokens never change, so they are stored rather than recomputed. Each layer gets a dictionary `{"k": ..., "v": ...}`. On each call, the new keys and values are concatenated onto the stored ones along the sequence dimension, and the cache is updated.

Two details matter:

- Keys are cached after RoPE, so their positions are already applied.
- The cache holds `n_kv_heads` heads, before the GQA repeat. This is where GQA's memory saving comes from.

For RoPE to be correct with a cache, a new token must be rotated for its real position, not position 0. `LLM.forward` handles this with `start_pos`, which offsets the slice of the cos and sin tables.

### Causal masking

Each token may only attend to itself and earlier tokens. The code handles three cases:

| Case | Example | Mask used |
|---|---|---|
| One new token (T = 1) | Each decoding step | None. The token may see the whole cache |
| Several tokens, no cache yet (T > 1, cache length equals T) | Training, or the first prefill | `is_causal=True`, the standard lower-triangular mask |
| Several tokens with an existing cache (T > 1, cache length S > T) | A second prefill onto a cache | An explicit mask `ones(T, S).tril(S - T)` |

In the third case, the queries are the last T of S positions. The shifted triangle lets each new query see all cached tokens plus the new tokens up to and including itself.

Attention itself is `F.scaled_dot_product_attention`, which computes `softmax(Q K^T / sqrt(head_dim) + mask) V` and uses a fused kernel where one is available. Dropout is applied only while training.

### SwiGLU feed-forward

```
out = down( silu(gate(x)) * up(x) )
```

The token's vector is projected twice to size `d_ff`. One projection, after the SiLU (Swish) activation, acts as a gate. The other is the content. Multiplying them element by element lets the gate scale each dimension of the content up or down depending on the input. The result is projected back to `d_model`.

There are three weight matrices instead of the usual two, so `d_ff` is set smaller than the classic `4 * d_model` to keep the parameter count similar. With `d_model = 512` the default is 1408, which is about `8/3 * 512 = 1365` rounded up to a multiple of 64.

Like every MLP in a Transformer, it processes each token on its own. Tokens exchange information only in attention.

### Mixture of experts (MoE)

When `n_experts > 0`, every block's MLP is replaced by `n_experts` separate SwiGLU experts and a router.

1. The router, a linear layer from `d_model` to `n_experts`, scores every expert for every token, and a softmax turns the scores into probabilities.
2. Each token keeps its `top_k` most probable experts. Their probabilities are renormalized to sum to 1.
3. Each expert runs only on the tokens routed to it. Its outputs are weighted and added back into place with `index_add_`.
4. A load-balancing loss is computed and stored in `self.aux_loss`.

The load-balancing loss is

```
aux_loss = n_experts * sum over experts of (f_e * P_e)
```

where `f_e` is the fraction of routing slots that went to expert e and `P_e` is the mean router probability for expert e. It equals 1 when tokens are spread perfectly evenly and grows when the router favours a few experts. `LLM.forward` adds `0.01 * aux_loss`, summed over all layers, to the training loss.

MoE increases the total number of parameters while keeping the compute per token fixed, since each token only passes through `top_k` experts.

### Transformer block (pre-norm)

```
x = x + Attention(RMSNorm(x))
x = x + MLP(RMSNorm(x))
```

The norm is applied to the input of each sub-layer, not to the residual stream itself. This is pre-norm. In post-norm, used by the original Transformer, the norm comes after the addition: `x = Norm(x + f(x))`. Pre-norm leaves a clean path through the residual connections from the first layer to the last, which makes deep models train more stably. Because the residual stream is never normalized inside the blocks, a final RMSNorm is applied before the output layer.

The block's input and output have the same shape, (B, T, d_model), so blocks can be stacked.

### Weight tying

With `tie_embeddings = True`, `lm_head.weight` is the same tensor as `embed.weight`. The score for each token is then the dot product between the model's final vector and that token's embedding. This saves `vocab_size * d_model` parameters: 16,384,000 with the defaults.

### Initialization

- Every linear and embedding weight starts as N(0, 0.02).
- The two projections that write into the residual stream, attention's `wo` and every MLP's `down`, use a smaller standard deviation: `0.02 / sqrt(2 * n_layers)`. Each block adds two outputs to the residual stream, so without this scaling the stream would grow with depth. The factor 2 counts the attention and MLP outputs of each block.
- RMSNorm weights start at 1.

Small initial weights give small initial scores, so the untrained model's first prediction is close to uniform over the vocabulary. That makes the starting loss close to `ln(vocab_size)`, which the smoke test checks.

### Generation

`LLM.generate` works in two stages:

1. **Prefill.** The whole prompt is run once, which fills every layer's KV cache.
2. **Decode.** One token at a time: the last position's scores are divided by the temperature, filtered by top-k and top-p, turned into probabilities and sampled. The new token is appended, then fed in alone with `start_pos` set to its position, reusing the cache.

| Option | Effect |
|---|---|
| `temperature` | Below 1 sharpens the distribution, above 1 flattens it |
| `top_k` | Keeps only the k highest-scoring tokens |
| `top_p` | Keeps the smallest set of tokens whose probabilities add up to p |
| `eos_id` | Stops when every sequence in the batch samples this token at the same step |

Generation also stops when the sequence reaches `max_seq_len`.

## Smoke test

Running `main.py` builds two small models and checks each one three ways. The two models are compute-matched:

| Model | vocab | d_model | layers | heads | kv heads | MLP |
|---|---|---|---|---|---|---|
| dense | 1000 | 256 | 4 | 8 | 2 | one SwiGLU, `d_ff = 704` |
| moe | 1000 | 256 | 4 | 8 | 2 | 4 experts with `d_ff = 352`, top-2 |

Each MoE token goes through 2 experts of size 352, so its MLP compute matches the dense model's single MLP of size 704, while it has twice as many MLP parameters in total.

### Output

```
[dense] params=2.82M  logits=(2, 64, 1000)  loss=6.949 (ln V = 6.908)
[dense] kv-cache max diff = 4.77e-07
[dense] generated shape = (1, 15)
[moe] params=4.99M  logits=(2, 64, 1000)  loss=7.036 (ln V = 6.908)
[moe] kv-cache max diff = 4.02e-07
[moe] generated shape = (1, 15)
```

### Checks

| Check | Result | What it verifies |
|---|---|---|
| Forward and backward pass on random tokens | Both models run, and `loss.backward()` completes | Shapes line up and gradients flow through every component |
| Starting loss against ln(1000) = 6.908 | dense 6.949, moe 7.036 | The initialization gives a near-uniform first prediction |
| Last-position scores, cached against uncached | Maximum difference 4.77e-07 (dense) and 4.02e-07 (moe) | The KV cache, the RoPE position offset and the causal mask agree with a full forward pass |
| Generation from a 5-token prompt, 10 new tokens | Shape (1, 15) for both | The prefill and decode loop runs end to end |

The KV-cache test prefills 19 tokens, then decodes the 20th with the cache, and compares its scores with a single uncached pass over all 20 tokens. Differences around 1e-7 are float32 rounding.

The MoE loss includes the load-balancing term. Rerunning the test with the same seed and printing the two parts separately gave a cross-entropy of 6.995 and an aux loss of 1.004, 1.026, 1.019 and 1.041 in the four layers. These are close to 1, the value for perfectly balanced routing, which is expected from an untrained router. They add `0.01 * 4.09 = 0.041` to the loss.

### What the smoke test does not show

The models are never trained, so nothing here shows that golem can learn. The test checks shapes, gradients, initialization and the consistency of cached decoding. The generated tokens are random ids.

## Parameter count

`num_params()` excludes the token embedding by default. With weight tying, the output layer shares that matrix, so it is excluded too.

### Dense smoke-test model

d_model 256, 4 layers, 8 heads, 2 key/value heads, head_dim 32, d_ff 704, vocab 1000.

| Part | Calculation | Parameters |
|---|---|---|
| Token embedding (tied with output) | 1000 * 256 | 256,000 |
| Attention: `wq` | 256 * 256 | 65,536 |
| Attention: `wk` | 256 * 64 | 16,384 |
| Attention: `wv` | 256 * 64 | 16,384 |
| Attention: `wo` | 256 * 256 | 65,536 |
| QK-Norm weights | 2 * 32 | 64 |
| SwiGLU: `gate`, `up`, `down` | 3 * 256 * 704 | 540,672 |
| Two block RMSNorms | 2 * 256 | 512 |
| One block | sum of the rows above, without the embedding | 705,088 |
| Four blocks | 4 * 705,088 | 2,820,352 |
| Final RMSNorm | 256 | 256 |
| Non-embedding total | 2,820,352 + 256 | 2,820,608 |
| Total | 2,820,608 + 256,000 | 3,076,608 |

The printed `params=2.82M` is the non-embedding total.

### MoE smoke-test model

The same model, with each MLP replaced by 4 experts of `d_ff = 352`.

| Part | Calculation | Parameters |
|---|---|---|
| Experts | 4 * 3 * 256 * 352 | 1,081,344 |
| Router | 256 * 4 | 1,024 |
| MoE layer | | 1,082,368 |
| One block | 163,904 attention + 1,082,368 MoE + 512 norms | 1,246,784 |
| Four blocks | 4 * 1,246,784 | 4,987,136 |
| Non-embedding total | 4,987,136 + 256 | 4,987,392 |
| Total | 4,987,392 + 256,000 | 5,243,392 |

The printed `params=4.99M` is the non-embedding total. Per token, only 2 experts run, which is 540,672 expert parameters per layer: the same as the dense model's MLP.

### Default configuration

`Config()` with no arguments. This model is not run by the smoke test. The counts below come from constructing it and counting its parameters.

| Part | Parameters |
|---|---|
| Token embedding (tied with output), 32000 * 512 | 16,384,000 |
| Attention per layer, including QK-Norm | 655,488 |
| SwiGLU per layer, 3 * 512 * 1408 | 2,162,688 |
| Block RMSNorms per layer, 2 * 512 | 1,024 |
| One block | 2,819,200 |
| Eight blocks | 22,553,600 |
| Final RMSNorm | 512 |
| Non-embedding total | 22,554,112 |
| Total | 38,938,112 |

## Known limitations

These come from reading the code. None of them affect the smoke test.

- **The KV cache grows with `torch.cat`.** Every decoding step copies the whole cache. A fixed-size, preallocated cache would avoid this.
- **`generate` switches the model to eval mode and leaves it there.** Calling it during training turns dropout off for the rest of training unless `model.train()` is called afterwards.
- **MoE loops over experts in Python.** Each expert runs as a separate call, which is slow with many experts. There is no capacity limit per expert, so no tokens are dropped, but nothing stops one expert from receiving most tokens apart from the load-balancing loss.
- **The aux-loss weight, 0.01, is fixed in `LLM.forward`** rather than set in `Config`. It also assumes that every layer is an MoE layer when `n_experts > 0`.
- **No padding mask for attention.** Prompts in one batch must have the same length. The loss can skip target positions marked -100, but padded positions are still attended to.
- **EOS handling is batch-wide.** Generation stops only when every sequence samples `eos_id` at the same step. Sequences that finish earlier keep generating.
- **Dropout covers attention only.** There is no dropout on the residual stream or the embeddings. The default is 0.
- **The context length is fixed at `max_seq_len`.** There is no RoPE scaling for longer contexts.

## Where the components come from

golem was not written by following these papers. They are listed as the original sources of each component.

| Component | Introduced in |
|---|---|
| Transformer, scaled dot-product attention | Vaswani et al., 2017 |
| Sparsely-gated mixture of experts | Shazeer et al., 2017 |
| Weight tying | Press and Wolf, 2017 |
| Swish / SiLU activation | Ramachandran, Zoph and Le, 2017 |
| Multi-query attention | Shazeer, 2019 |
| Top-p (nucleus) sampling | Holtzman et al., 2019 |
| RMSNorm | Zhang and Sennrich, 2019 |
| GLU variants, including SwiGLU | Shazeer, 2020 |
| Pre-norm analysis | Xiong et al., 2020 |
| QK-Norm | Henry et al., 2020 |
| Load-balancing loss in the form used here | Fedus, Zoph and Shazeer, 2021 |
| Rotary position embeddings | Su et al., 2021 |
| Grouped-query attention | Ainslie et al., 2023 |

### Citations
 
```bibtex
@misc{vaswani2017attention,
    title   = {Attention Is All You Need},
    author  = {Ashish Vaswani and Noam Shazeer and Niki Parmar and Jakob Uszkoreit and Llion Jones and Aidan N. Gomez and Lukasz Kaiser and Illia Polosukhin},
    year    = {2017},
    eprint  = {1706.03762},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/1706.03762}
}
 
@misc{shazeer2017outrageously,
    title   = {Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer},
    author  = {Noam Shazeer and Azalia Mirhoseini and Krzysztof Maziarz and Andy Davis and Quoc Le and Geoffrey Hinton and Jeff Dean},
    year    = {2017},
    eprint  = {1701.06538},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/1701.06538}
}
 
@misc{press2017using,
    title   = {Using the Output Embedding to Improve Language Models},
    author  = {Ofir Press and Lior Wolf},
    year    = {2017},
    eprint  = {1608.05859},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/1608.05859}
}
 
@misc{ramachandran2017searching,
    title   = {Searching for Activation Functions},
    author  = {Prajit Ramachandran and Barret Zoph and Quoc V. Le},
    year    = {2017},
    eprint  = {1710.05941},
    archivePrefix = {arXiv},
    primaryClass = {cs.NE},
    url     = {https://arxiv.org/abs/1710.05941}
}
 
@misc{shazeer2019fast,
    title   = {Fast Transformer Decoding: One Write-Head is All You Need},
    author  = {Noam Shazeer},
    year    = {2019},
    eprint  = {1911.02150},
    archivePrefix = {arXiv},
    primaryClass = {cs.NE},
    url     = {https://arxiv.org/abs/1911.02150}
}
 
@misc{holtzman2019curious,
    title   = {The Curious Case of Neural Text Degeneration},
    author  = {Ari Holtzman and Jan Buys and Li Du and Maxwell Forbes and Yejin Choi},
    year    = {2019},
    eprint  = {1904.09751},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/1904.09751}
}
 
@misc{zhang2019root,
    title   = {Root Mean Square Layer Normalization},
    author  = {Biao Zhang and Rico Sennrich},
    year    = {2019},
    eprint  = {1910.07467},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/1910.07467}
}
 
@misc{shazeer2020glu,
    title   = {GLU Variants Improve Transformer},
    author  = {Noam Shazeer},
    year    = {2020},
    eprint  = {2002.05202},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2002.05202}
}
 
@misc{xiong2020layer,
    title   = {On Layer Normalization in the Transformer Architecture},
    author  = {Ruibin Xiong and Yunchang Yang and Di He and Kai Zheng and Shuxin Zheng and Chen Xing and Huishuai Zhang and Yanyan Lan and Liwei Wang and Tie-Yan Liu},
    year    = {2020},
    eprint  = {2002.04745},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2002.04745}
}
 
@misc{henry2020query,
    title   = {Query-Key Normalization for Transformers},
    author  = {Alex Henry and Prudhvi Raj Dachapally and Shubham Pawar and Yuxuan Chen},
    year    = {2020},
    eprint  = {2010.04245},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/2010.04245}
}
 
@misc{fedus2021switch,
    title   = {Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity},
    author  = {William Fedus and Barret Zoph and Noam Shazeer},
    year    = {2021},
    eprint  = {2101.03961},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url     = {https://arxiv.org/abs/2101.03961}
}
 
@misc{su2021roformer,
    title   = {RoFormer: Enhanced Transformer with Rotary Position Embedding},
    author  = {Jianlin Su and Yu Lu and Shengfeng Pan and Ahmed Murtadha and Bo Wen and Yunfeng Liu},
    year    = {2021},
    eprint  = {2104.09864},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/2104.09864}
}
 
@misc{ainslie2023gqa,
    title   = {GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints},
    author  = {Joshua Ainslie and James Lee-Thorp and Michiel de Jong and Yury Zemlyanskiy and Federico Lebr{\'o}n and Sumit Sanghai},
    year    = {2023},
    eprint  = {2305.13245},
    archivePrefix = {arXiv},
    primaryClass = {cs.CL},
    url     = {https://arxiv.org/abs/2305.13245}
}
```