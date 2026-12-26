# Power-Law (Escort) Companding for Low-Bit LLM Weight Quantization

A controlled study of where the reconstruction levels should sit in 3-bit and 4-bit post-training weight quantization of `Qwen/Qwen2.5-3B-Instruct`.

Every method uses the same group-wise absmax scaling (group size 128), the same bit budget and the same nearest-level rounding. The only thing that changes is the placement of the $K = 2^b$ levels inside $[-1, 1]$, controlled by a single exponent $\gamma \in [0, 1]$. This applies the power-law (escort) companding rule from [arXiv:2511.02728](https://arxiv.org/abs/2511.02728), originally proposed for time-encoding machines, to LLM weights.

## Main results

| Bits | Metric | Uniform ($\gamma = 0$) | $\gamma = 0.1$ | Panter-Dite ($\gamma = 1/3$) | Lloyd-Max | NormalFloat |
|---|---|---:|---:|---:|---:|---:|
| 3 | Weight SQNR (dB) | 12.94 | 13.66 | 14.33 | 14.33 | 13.50 |
| 3 | WikiText-2 perplexity | 241.6 | 130.3 | 41.1 | 43.7 | 42.1 |
| 3 | ARC-Challenge acc_norm | 27.4% | 34.4% | 40.1% | 37.4% | 39.2% |
| 4 | Weight SQNR (dB) | 19.04 | 19.72 | 20.21 | 20.38 | 20.17 |
| 4 | WikiText-2 perplexity | 15.69 | 14.39 | 13.64 | 13.40 | 13.39 |
| 4 | ARC-Challenge acc_norm | 52.8% | 50.4% | 47.5% | 48.6% | 50.2% |

The FP16 model scores a perplexity of 11.93 and 48.0% on ARC-Challenge. With one 16-bit scale per group of 128 weights, 3-bit storage costs 3.125 bits per weight (5.12x compression of the linear layers) and 4-bit storage costs 4.125 bits per weight (3.88x).

- **3-bit.** Moving from uniform levels to $\gamma = 1/3$ cuts perplexity from 241.6 to 41.1, raises weight SQNR by 1.39 dB and raises ARC-Challenge accuracy from 27.4% to 40.1%. This single-parameter rule matches Lloyd-Max on SQNR and is on par with Lloyd-Max and NormalFloat on perplexity and ARC.
- **4-bit.** $\gamma = 1/3$ lowers perplexity by 13% relative to uniform (15.69 to 13.64) and comes within 0.25 perplexity points of Lloyd-Max and NormalFloat.
- **Sensitivity to $\gamma$.** Quality follows a clear U-shape. $\gamma = 0.1$, the best setting for time-encoding machines in the earlier paper, already improves on uniform but is not optimal for LLM weights. $\gamma = 1$ (pure quantile placement) packs the levels near zero and clips large weights, and at 3 bits the model collapses (perplexity about 149,000, ARC 24.1%, below chance).

ARC-Challenge has 1,172 questions, so a single run near 50% accuracy has a standard error of about 1.5 points. Small ARC differences, including uniform 4-bit scoring above FP16, are within that noise. Perplexity and SQNR are the more reliable rankings at 4 bits.

![Results against gamma](results/plots/02_results_vs_gamma.png)

The figure plots weight SQNR, WikiText-2 perplexity (log scale) and ARC-Challenge accuracy against $\gamma$ for both bit-widths, with the Lloyd-Max and NormalFloat baselines marked. Both SQNR curves peak at $\gamma = 1/3$.

## Method

### Group-wise normalization and fake quantization

The 252 linear projections of the model (`q, k, v, o, gate, up, down` in every layer; embeddings and the output head are left in FP16) are split into groups of 128 weights. Each group is divided by its largest absolute value,

$$s_g = \max_{i \in g} |w_i|, \qquad x_i = w_i / s_g \in [-1, 1],$$

each normalized weight is mapped to its nearest level $c_k$ of a shared codebook, and the result is rescaled, $\hat w_i = s_g\, c_k$. Every method uses identical fake quantization (weights are dequantized to FP16 for evaluation), so only the level placement differs.

### Escort companding

Let $p(x)$ be the empirical density of the normalized weights (a 2,048-bin histogram fitted on 4 million sampled weights). The escort density with exponent $\gamma$ and its CDF are

$$p_\gamma(x) = \frac{p(x)^\gamma}{\int_{-1}^{1} p(u)^\gamma\, du}, \qquad F_\gamma(x) = \int_{-1}^{x} p_\gamma(u)\, du,$$

and the levels are equally spaced in the companded domain:

$$c_k = F_\gamma^{-1}\!\left(\frac{k + 0.5}{K}\right), \qquad k = 0, \dots, K - 1.$$

$\gamma = 0$ gives uniform levels, $\gamma = 1$ gives equal-probability (quantile) levels, and intermediate values interpolate between them. Decision boundaries are the midpoints between adjacent levels, which is the optimal (nearest-neighbour) rule for any fixed codebook.

### Why $\gamma = 1/3$

In the high-resolution limit, the mean squared error of a quantizer with level density $\lambda(x)$ is

$$D \approx \frac{1}{12K^2} \int \frac{p(x)}{\lambda(x)^2}\, dx,$$

which is minimized by $\lambda^*(x) \propto p(x)^{1/3}$ (Panter and Dite, 1951). This is exactly the escort density with $\gamma = 1/3$. The experiments confirm that this theoretical optimum is also the best setting in practice, for both SQNR and perplexity.

### Baselines

- **Lloyd-Max:** quantile-initialized, alternating nearest-level assignment and centroid updates (up to 50 iterations on 200,000 sampled weights).
- **NormalFloat:** levels at quantiles of a standard normal distribution, scaled to $[-1, 1]$ (a symmetric variant of the NF4 construction used in QLoRA).

### Evaluation

- **Weight SQNR:** $10 \log_{10}\!\big(\sum_i w_i^2 / \sum_i (w_i - \hat w_i)^2\big)$ over all quantized weights.
- **WikiText-2 perplexity:** non-overlapping 512-token windows over the first 4,096 test tokens.
- **ARC-Challenge:** zero-shot, all 1,172 test questions, scored by length-normalized log-likelihood of each answer (acc_norm).

The normalized weights have an excess kurtosis of 0.27, and exactly one weight per group sits at $\pm 1$ (0.78% of all weights). Their distribution is shown in the figure below, together with the 3-bit level placements for different values of $\gamma$.

![Weight distribution and 3-bit codebooks](results/plots/01_distribution_and_codebooks.png)

The quantizer code also includes bit-packing (two 4-bit or eight 3-bit indices per one or three bytes), with unit tests confirming exact round-trips. A synthetic check on Laplace data reproduces the expected ordering: 3-bit SQNR of 11.17 dB (uniform), 13.33 dB ($\gamma = 1/3$), 8.63 dB ($\gamma = 1$) and 13.51 dB (Lloyd-Max).

## Limitations

- Fake quantization only. There are no fused low-bit kernels, so the study measures accuracy, not inference speed.
- One global codebook is shared by all layers of a single model. There are no per-layer codebooks, outlier handling or Hessian-based error compensation as in GPTQ or AWQ, which could be combined with this placement rule.
- 2-bit quantization is excluded, because simple round-to-nearest 2-bit quantization fails regardless of level placement.

## Full results

All 21 runs (FP16, escort with $\gamma \in \{0, 0.05, 0.1, 0.2, 1/3, 0.5, 0.7, 1\}$, Lloyd-Max and NormalFloat at 3 and 4 bits) are in `results/summary_simple.csv` and `results/summary.md`. Each run took about 104 seconds on a single Tesla T4.

## Repository layout

| Path | Contents |
|---|---|
| `run_experiment.py` | Command-line runner with resume after interruption |
| `src/quantizers.py` | Escort, Lloyd-Max and NormalFloat codebooks, bit-packing, fake quantization and unit tests |
| `src/evaluate.py` | Model loading, weight backup and restore, perplexity and ARC evaluation |
| `src/plot_results.py` | Figures |
| `notebooks/escort_companding_weights.ipynb` | Executed notebook with all outputs |
| `results/` | Configuration, metadata, result tables, run log and figures |

## Reproducing

```bash
pip install -r requirements.txt

python -m src.quantizers                       # unit tests and the synthetic Laplace check (seconds, CPU)
python run_experiment.py --out-dir ./run       # full sweep, about 36 minutes on one T4
python run_experiment.py --out-dir ./run --arc-samples 200   # faster check on 200 ARC questions
```

## References

1. K. Yashaswini, A. Arora and S. Mulleti, "A Non-Uniform Quantization Framework for Time-Encoding Machines," [arXiv:2511.02728](https://arxiv.org/abs/2511.02728), 2025.
2. P. F. Panter and W. Dite, "Quantization Distortion in Pulse-Count Modulation with Nonuniform Spacing of Levels," Proceedings of the IRE, 39(1):44-48, 1951.
3. S. P. Lloyd, "Least Squares Quantization in PCM," IEEE Transactions on Information Theory, 28(2):129-137, 1982.
4. T. Dettmers, A. Pagnoni, A. Holtzman and L. Zettlemoyer, "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023.
