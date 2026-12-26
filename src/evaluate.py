"""Model loading, pristine weight backup, profiling, WikiText-2 PPL, and ARC-Challenge eval."""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Tuple

import numpy as np
from datasets import load_dataset
from scipy.stats import kurtosis
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .quantizers import quantize_weight_tensor_with_stats, sqnr_db

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

_TF_VER = getattr(transformers, "__version__", "4.0.0")
IS_TRANSFORMERS_V5 = int(_TF_VER.split(".", 1)[0]) >= 5


def detect_dtype() -> torch.dtype:
    """Use BF16 when natively supported by CUDA hardware, otherwise FP16."""
    if not torch.cuda.is_available():
        return torch.float16
    try:
        use_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        use_bf16 = bool(torch.cuda.is_bf16_supported())
    return torch.bfloat16 if use_bf16 else torch.float16


def load_model_and_tokenizer(model_name: str, dtype: torch.dtype | None = None):
    """Load an ungated Hugging Face causal LM and its tokenizer in evaluation mode."""
    if dtype is None:
        dtype = detect_dtype()
    print(f"Loading {model_name} in {dtype}...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kw = dict(device_map="auto", attn_implementation="sdpa")
    if IS_TRANSFORMERS_V5:
        kw["dtype"] = dtype
        kw["use_kernels"] = False
    else:
        kw["torch_dtype"] = dtype
    try:
        mdl = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    except TypeError:
        kw.pop("use_kernels", None)
        if "dtype" in kw:
            kw["torch_dtype"] = kw.pop("dtype")
        mdl = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    mdl.eval()
    mdl.config.use_cache = False
    return mdl, tok


def get_quant_linear_modules(mdl: nn.Module) -> List[Tuple[str, nn.Linear]]:
    """Collect all transformer attention/MLP linear projections (excluding embeddings/lm_head)."""
    mods = []
    for name, mod in mdl.named_modules():
        if isinstance(mod, nn.Linear) and name.endswith(TARGET_SUFFIXES):
            if "embed_tokens" in name or "lm_head" in name:
                continue
            mods.append((name, mod))
    return mods


def restore_weights(modules: List[Tuple[str, nn.Linear]], orig_weights: Dict[str, torch.Tensor]) -> None:
    """Copy pristine FP16/BF16 linear weights back onto the model."""
    with torch.no_grad():
        for name, mod in modules:
            mod.weight.data.copy_(orig_weights[name].to(device=mod.weight.device, dtype=mod.weight.dtype))


def profile_and_sample_weights(
    modules: List[Tuple[str, nn.Linear]],
    orig_weights: Dict[str, torch.Tensor],
    group_size: int = 128,
    total_samples: int = 4_000_000,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Sample group-absmax normalized weights across all linear modules and estimate excess kurtosis.

    Returns:
        (global_samples, excess_kurtosis)
    """
    rng_t = torch.Generator().manual_seed(seed)
    n_tensors = len(modules)
    per_tensor_budget = max(8192, total_samples // max(n_tensors, 1))
    global_chunks = []

    for name, _ in tqdm(modules, desc="Sampling weight distribution", leave=False):
        w = orig_weights[name].float().reshape(-1)
        pad = (-w.numel()) % group_size
        wp = F.pad(w, (0, pad)) if pad else w
        g = wp.view(-1, group_size)
        scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        x_norm = (g / scale).reshape(-1)[: w.numel()]

        n_el = w.numel()
        if n_el > per_tensor_budget:
            idx = torch.randperm(n_el, generator=rng_t)[:per_tensor_budget]
            xn_s = x_norm[idx]
        else:
            xn_s = x_norm
        global_chunks.append(xn_s.numpy().astype(np.float32))

    global_samples = np.concatenate(global_chunks)
    kurt = float(kurtosis(np.concatenate([c[:50000] for c in global_chunks]), fisher=True))
    print(
        f"Sampled {global_samples.size:,} normalized weights | excess kurtosis = {kurt:.2f} "
        f"(0 = Gaussian; positive = heavy-tailed)"
    )
    return global_samples, kurt


def apply_quantization(
    modules: List[Tuple[str, nn.Linear]],
    orig_weights: Dict[str, torch.Tensor],
    cb: np.ndarray,
    bounds: np.ndarray,
    device: str,
    group_size: int = 128,
    chunk_elems: int = 4_194_304,
) -> Tuple[float, float, int]:
    """Quantize every linear layer from pristine CPU weights and return (SQNR dB, MSE, n_weights)."""
    sig_tot, err_tot, n_weights = 0.0, 0.0, 0
    cb_g = torch.tensor(cb, device=device, dtype=torch.float32)
    bd_g = torch.tensor(bounds, device=device, dtype=torch.float32)

    with torch.no_grad():
        for name, mod in modules:
            w_orig = orig_weights[name]
            n_weights += w_orig.numel()
            w_q, s2, e2 = quantize_weight_tensor_with_stats(
                w_orig, cb_g, bd_g, group_size=group_size, chunk_elems=chunk_elems
            )
            mod.weight.data.copy_(w_q.to(device=mod.weight.device, dtype=mod.weight.dtype))
            sig_tot += s2
            err_tot += e2

    return sqnr_db(sig_tot, err_tot), err_tot / max(n_weights, 1), n_weights


def load_eval_datasets(arc_samples: int | None = None):
    """Load WikiText-2 raw test split and ARC-Challenge test split."""
    print("Loading evaluation datasets...")
    wiki_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n\n".join([t for t in wiki_test["text"] if len(t.strip()) > 0])

    arc_raw = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_eval = (
        arc_raw.select(range(min(arc_samples, len(arc_raw))))
        if arc_samples is not None
        else arc_raw
    )
    return wiki_text, arc_eval


def tokenize_wiki_test(tok, wiki_text: str, eval_tokens: int) -> torch.Tensor:
    """Tokenize WikiText-2 text and keep the first eval_tokens tokens."""
    prev_lvl = logging.getLogger("transformers.tokenization_utils_base").level
    logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
    try:
        ids = tok(wiki_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    finally:
        logging.getLogger("transformers.tokenization_utils_base").setLevel(prev_lvl)
    return ids[:eval_tokens].unsqueeze(0)


@torch.no_grad()
def eval_wikitext_ppl(
    mdl: nn.Module,
    test_ids: torch.Tensor,
    device: str,
    chunk_size: int = 512,
) -> float:
    """Non-overlapping chunk perplexity (GPTQ/AWQ protocol): exp(sum NLL / total tokens)."""
    nll_total, n_tok_total = 0.0, 0
    seq_len = test_ids.size(1)
    for start in range(0, seq_len - 1, chunk_size):
        end = min(start + chunk_size, seq_len)
        if end - start < 2:
            break
        chunk = test_ids[:, start:end].to(device)
        logits = mdl(input_ids=chunk, use_cache=False).logits.float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = chunk[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        nll_total += float(loss.item())
        n_tok_total += int(shift_labels.numel())
    return math.exp(nll_total / max(n_tok_total, 1))


@torch.no_grad()
def eval_arc_challenge_acc_norm(mdl: nn.Module, tok, dataset, device: str) -> float:
    """Zero-shot multiple-choice accuracy normalized by answer character length (lm-eval acc_norm)."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    correct, total = 0, 0

    for row in dataset:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold_idx = labels.index(row["answerKey"])
        prompt = f"Question: {row['question'].strip()}\nAnswer:"
        p_ids = tok.encode(prompt, add_special_tokens=True)

        seqs, cont_starts, char_lens = [], [], []
        for c_text in texts:
            cont_str = " " + c_text.strip()
            full_ids = tok.encode(prompt + cont_str, add_special_tokens=True)
            if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
                c_start = len(p_ids)
            else:
                c_ids = tok.encode(cont_str, add_special_tokens=False) or [pad_id]
                full_ids = p_ids + c_ids
                c_start = len(p_ids)
            seqs.append(full_ids)
            cont_starts.append(c_start)
            char_lens.append(max(len(c_text.strip()), 1))

        max_l = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            msk[i, : len(s)] = 1

        logits = mdl(input_ids=inp, attention_mask=msk, use_cache=False).logits.float()
        scores = []
        for i, s in enumerate(seqs):
            cs, ce = cont_starts[i], len(s)
            ll = (
                -1e9
                if ce <= cs
                else -float(
                    F.cross_entropy(logits[i, cs - 1 : ce - 1, :], inp[i, cs:ce], reduction="sum").item()
                )
            )
            scores.append(ll / char_lens[i])

        if int(np.argmax(scores)) == gold_idx:
            correct += 1
        total += 1

    return correct / max(total, 1)
