#!/usr/bin/env python3
"""Critical real-activation experiment for OnPolicyScan-TTT.

Runs on the pretrained 15M TinyStories Llama checkpoint from llama2.c.
Measures:
  * exact affine-scan equivalence to literal sequential on-policy updates,
  * divergence of the base-weight/off-policy approximation,
  * numerical rank and truncation error of the composed transition,
  * low-rank factor storage versus a dense mutable down-projection delta.

This is deliberately NumPy-only so it can run on a stock CPU runner.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    shared_classifier: bool
    version: int


@dataclass
class Weights:
    tok_embeddings: np.ndarray
    rms_att: np.ndarray
    wq: np.ndarray
    wk: np.ndarray
    wv: np.ndarray
    wo: np.ndarray
    rms_ffn: np.ndarray
    w1: np.ndarray
    w2: np.ndarray
    w3: np.ndarray
    rms_final: np.ndarray


def _take(flat: np.ndarray, cursor: int, shape: Tuple[int, ...]) -> Tuple[np.ndarray, int]:
    n = int(np.prod(shape, dtype=np.int64))
    end = cursor + n
    if end > flat.size:
        raise ValueError(f"checkpoint ended early: need {n} floats at {cursor}, have {flat.size-cursor}")
    return flat[cursor:end].reshape(shape), end


def load_checkpoint(path: str) -> Tuple[Config, Weights]:
    with open(path, "rb") as f:
        first = struct.unpack("<I", f.read(4))[0]
        if first == 0x616B3432:
            version = struct.unpack("<i", f.read(4))[0]
            if version != 1:
                raise ValueError(f"Only fp32 checkpoint versions 0/1 are supported; got version {version}")
            dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = struct.unpack("<7i", f.read(28))
            shared_classifier = bool(struct.unpack("<B", f.read(1))[0])
            data_offset = 256
        else:
            f.seek(0)
            dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_signed, seq_len = struct.unpack("<7i", f.read(28))
            version = 0
            shared_classifier = vocab_signed > 0
            vocab_size = abs(vocab_signed)
            data_offset = 28

    cfg = Config(dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len, shared_classifier, version)
    if dim % n_heads != 0 or n_heads % n_kv_heads != 0:
        raise ValueError(f"invalid head configuration: {cfg}")
    kv_dim = dim * n_kv_heads // n_heads
    flat = np.memmap(path, mode="r", dtype="<f4", offset=data_offset)
    c = 0

    if version == 0:
        tok_embeddings, c = _take(flat, c, (vocab_size, dim))
        rms_att, c = _take(flat, c, (n_layers, dim))
        wq, c = _take(flat, c, (n_layers, dim, dim))
        wk, c = _take(flat, c, (n_layers, kv_dim, dim))
        wv, c = _take(flat, c, (n_layers, kv_dim, dim))
        wo, c = _take(flat, c, (n_layers, dim, dim))
        rms_ffn, c = _take(flat, c, (n_layers, dim))
        w1, c = _take(flat, c, (n_layers, hidden_dim, dim))
        w2, c = _take(flat, c, (n_layers, dim, hidden_dim))
        w3, c = _take(flat, c, (n_layers, hidden_dim, dim))
        rms_final, c = _take(flat, c, (dim,))
    else:
        rms_att, c = _take(flat, c, (n_layers, dim))
        rms_ffn, c = _take(flat, c, (n_layers, dim))
        rms_final, c = _take(flat, c, (dim,))
        tok_embeddings, c = _take(flat, c, (vocab_size, dim))
        wq, c = _take(flat, c, (n_layers, dim, dim))
        wk, c = _take(flat, c, (n_layers, kv_dim, dim))
        wv, c = _take(flat, c, (n_layers, kv_dim, dim))
        wo, c = _take(flat, c, (n_layers, dim, dim))
        w1, c = _take(flat, c, (n_layers, hidden_dim, dim))
        w2, c = _take(flat, c, (n_layers, dim, hidden_dim))
        w3, c = _take(flat, c, (n_layers, hidden_dim, dim))

    return cfg, Weights(tok_embeddings, rms_att, wq, wk, wv, wo, rms_ffn, w1, w2, w3, rms_final)


class BinaryTokenizer:
    def __init__(self, path: str, vocab_size: int):
        self.vocab: List[bytes] = []
        self.scores: List[float] = []
        with open(path, "rb") as f:
            raw = f.read(4)
            if len(raw) != 4:
                raise ValueError("bad tokenizer header")
            self.max_token_length = struct.unpack("<I", raw)[0]
            for _ in range(vocab_size):
                score, length = struct.unpack("<fI", f.read(8))
                token = f.read(length)
                self.scores.append(float(score))
                self.vocab.append(token)
        self.lookup: Dict[bytes, int] = {tok: i for i, tok in enumerate(self.vocab)}

    def encode(self, text: str, bos: bool = True, eos: bool = False) -> List[int]:
        tokens: List[int] = [1] if bos else []
        data = text.encode("utf-8")
        if data:
            space_id = self.lookup.get(b" ")
            if space_id is not None:
                tokens.append(space_id)
        for b in data:
            tokens.append(self.lookup.get(bytes([b]), b + 3))
        while len(tokens) >= 2:
            best_score = -float("inf")
            best_idx = -1
            best_tok = -1
            for i in range(len(tokens) - 1):
                candidate = self.lookup.get(self.vocab[tokens[i]] + self.vocab[tokens[i + 1]])
                if candidate is not None and self.scores[candidate] > best_score:
                    best_score = self.scores[candidate]
                    best_idx = i
                    best_tok = candidate
            if best_idx < 0:
                break
            tokens[best_idx] = best_tok
            del tokens[best_idx + 1]
        if eos:
            tokens.append(2)
        return tokens


def rmsnorm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def apply_rope(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    t, h, dh = x.shape
    pair_dim = dh // 2
    inv_freq = 1.0 / (10000.0 ** (np.arange(pair_dim, dtype=np.float32) * 2.0 / dh))
    theta = positions[:, None] * inv_freq[None, :]
    cos = np.cos(theta).astype(np.float32)[:, None, :]
    sin = np.sin(theta).astype(np.float32)[:, None, :]
    pairs = x.reshape(t, h, pair_dim, 2)
    xr, xi = pairs[..., 0], pairs[..., 1]
    out = np.empty_like(pairs)
    out[..., 0] = xr * cos - xi * sin
    out[..., 1] = xr * sin + xi * cos
    return out.reshape(t, h, dh)


def softmax_last(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x).astype(np.float32)
    return e / np.sum(e, axis=-1, keepdims=True)


def forward_capture(token_ids: Sequence[int], cfg: Config, w: Weights, capture_layers: Sequence[int]) -> Dict[int, np.ndarray]:
    ids = np.asarray(token_ids, dtype=np.int64)
    t, d = ids.size, cfg.dim
    head_dim = d // cfg.n_heads
    x = np.asarray(w.tok_embeddings[ids], dtype=np.float32).copy()
    positions = np.arange(t, dtype=np.float32)
    causal_mask = np.triu(np.ones((t, t), dtype=bool), k=1)
    captures: Dict[int, np.ndarray] = {}
    for layer in range(cfg.n_layers):
        xn = rmsnorm(x, w.rms_att[layer])
        q = (xn @ w.wq[layer].T).reshape(t, cfg.n_heads, head_dim)
        k = (xn @ w.wk[layer].T).reshape(t, cfg.n_kv_heads, head_dim)
        v = (xn @ w.wv[layer].T).reshape(t, cfg.n_kv_heads, head_dim)
        q, k = apply_rope(q, positions), apply_rope(k, positions)
        if cfg.n_kv_heads != cfg.n_heads:
            rep = cfg.n_heads // cfg.n_kv_heads
            k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        qh, kh, vh = np.transpose(q, (1, 0, 2)), np.transpose(k, (1, 0, 2)), np.transpose(v, (1, 0, 2))
        scores = (qh @ np.transpose(kh, (0, 2, 1))) / math.sqrt(head_dim)
        scores[:, causal_mask] = -1.0e30
        attn = softmax_last(scores) @ vh
        attn = np.transpose(attn, (1, 0, 2)).reshape(t, d)
        x = x + attn @ w.wo[layer].T
        fn = rmsnorm(x, w.rms_ffn[layer])
        z = silu(fn @ w.w1[layer].T) * (fn @ w.w3[layer].T)
        if layer in capture_layers:
            captures[layer] = np.asarray(z, dtype=np.float32).copy()
        x = x + z @ w.w2[layer].T
    return captures


def row_unit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 / np.maximum(np.linalg.norm(x64, axis=1, keepdims=True), EPS)


def objective(w: np.ndarray, student: np.ndarray, teacher: np.ndarray) -> float:
    diff = (student - teacher) @ w.T
    return float(np.mean(diff * diff))


def build_updates(student: np.ndarray, teacher: np.ndarray, chunk_size: int, alpha: float):
    updates = []
    n = (student.shape[0] // chunk_size) * chunk_size
    for start in range(0, n, chunk_size):
        s = student[start:start + chunk_size].T
        t = teacher[start:start + chunk_size].T
        eta = alpha / max(float(np.linalg.norm(s, ord=2) ** 2), EPS)
        updates.append((-eta * (s - t), s, eta))
    return updates


def run_transition(w0, student, teacher, chunk_size, alpha, build_operator):
    updates = build_updates(student, teacher, chunk_size, alpha)
    w0 = np.asarray(w0, dtype=np.float64)
    w_seq, w_off = w0.copy(), w0.copy()
    p = np.eye(w0.shape[1], dtype=np.float64) if build_operator else None
    online_on, online_off = [], []
    for idx, (u, v, _eta) in enumerate(updates):
        sl = slice(idx * chunk_size, (idx + 1) * chunk_size)
        online_on.append(objective(w_seq, student[sl], teacher[sl]))
        online_off.append(objective(w_off, student[sl], teacher[sl]))
        w_seq += (w_seq @ u) @ v.T
        w_off += (w0 @ u) @ v.T
        if p is not None:
            p += (p @ u) @ v.T
    base_loss, on_loss, off_loss = objective(w0, student, teacher), objective(w_seq, student, teacher), objective(w_off, student, teacher)
    delta_norm = float(np.linalg.norm(w_seq - w0))
    result = {
        "alpha": alpha,
        "n_chunks": len(updates),
        "base_loss": base_loss,
        "on_loss": on_loss,
        "off_loss": off_loss,
        "on_vs_base": on_loss / max(base_loss, EPS),
        "off_vs_base": off_loss / max(base_loss, EPS),
        "off_vs_on": off_loss / max(on_loss, EPS),
        "offpolicy_gap_vs_weight": float(np.linalg.norm(w_off - w_seq) / max(np.linalg.norm(w_seq), EPS)),
        "offpolicy_gap_vs_update": float(np.linalg.norm(w_off - w_seq) / max(delta_norm, EPS)),
        "mean_online_on_loss": float(np.mean(online_on)),
        "mean_online_off_loss": float(np.mean(online_off)),
        "online_off_vs_on": float(np.mean(online_off) / max(np.mean(online_on), EPS)),
    }
    if p is not None:
        w_scan = w0 @ p
        result["scan_exactness_rel"] = float(np.linalg.norm(w_scan - w_seq) / max(np.linalg.norm(w_seq), EPS))
        result["operator"], result["w_on"] = p, w_seq
    return result


def effective_rank(s: np.ndarray, fraction: float) -> int:
    energy = s * s
    total = float(np.sum(energy))
    return 0 if total <= EPS else int(np.searchsorted(np.cumsum(energy), fraction * total) + 1)


def rank_analysis(p, w0, w_on, student, teacher, candidate_ranks):
    dmat = p - np.eye(p.shape[0], dtype=np.float64)
    u, s, vh = np.linalg.svd(dmat, full_matrices=False)
    total_energy = float(np.sum(s * s))
    ranks = {
        "r90": effective_rank(s, 0.90),
        "r95": effective_rank(s, 0.95),
        "r99": effective_rank(s, 0.99),
        "r999": effective_rank(s, 0.999),
        "numerical_rank_1e-10": int(np.sum(s > max(s[0] * 1e-10, 1e-12))) if s.size else 0,
    }
    truncations = []
    for r in candidate_ranks:
        if r <= 0 or r > s.size:
            continue
        dr = (u[:, :r] * s[:r][None, :]) @ vh[:r]
        wr = np.asarray(w0, dtype=np.float64) @ (np.eye(p.shape[0]) + dr)
        op_err = math.sqrt(max(total_energy - float(np.sum(s[:r] * s[:r])), 0.0) / max(total_energy, EPS))
        truncations.append({
            "rank": int(r),
            "operator_rel_error": float(op_err),
            "weight_update_rel_error": float(np.linalg.norm(wr - w_on) / max(np.linalg.norm(w_on - w0), EPS)),
            "loss_vs_exact_on": float(objective(wr, student, teacher) / max(objective(w_on, student, teacher), EPS)),
        })
    return {"singular_values": [float(x) for x in s[:min(256, len(s))]], "ranks": ranks, "truncations": truncations}


def aggregate(rows, keys):
    out = {}
    for key in keys:
        vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        out[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "min": float(np.min(vals)), "max": float(np.max(vals))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--corruption", type=float, default=0.15)
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    cfg, weights = load_checkpoint(args.model)
    tokenizer = BinaryTokenizer(args.tokenizer, cfg.vocab_size)
    seq_len = min(args.seq_len, cfg.seq_len)
    capture_layers = sorted(set([0, cfg.n_layers // 2, cfg.n_layers - 1]))
    roots = [
        "Once upon a time, a small rabbit named Pip found a silver key under an old oak tree. Pip asked every animal what the key could open, and each friend offered a careful idea. At sunset they discovered a tiny door in the hill, but Pip chose to knock before using the key. ",
        "Mia loved building little machines from wooden wheels, string, and bright paper. One rainy morning her toy bird would not flap, so she watched each part, changed one thing at a time, and finally found that a wet knot was holding the wing. She dried it and the bird flew across the room. ",
        "Leo and Noor planted three seeds beside the garden wall. They measured the soil, shared the water, and wrote down what changed each day. One seed grew quickly, one slowly, and one waited until the warm sun returned. ",
    ]
    trials, rank_records, singular_rows = [], [], []
    alphas = [0.10, 0.25, 0.50, 1.00]
    for trial_id, root in enumerate(roots):
        text = root
        while len(tokenizer.encode(text, bos=True)) < seq_len:
            text += root
        clean_ids = tokenizer.encode(text, bos=True)[:seq_len]
        rng = np.random.default_rng(20260824 + trial_id)
        corrupt_ids = list(clean_ids)
        positions = np.arange(1, seq_len)
        n_corrupt = max(1, int(round(args.corruption * (seq_len - 1))))
        chosen, source = rng.choice(positions, n_corrupt, replace=False), rng.choice(positions, n_corrupt, replace=True)
        for dst, src in zip(chosen, source):
            corrupt_ids[int(dst)] = clean_ids[int(src)]
        clean_features = forward_capture(clean_ids, cfg, weights, capture_layers)
        student_features = forward_capture(corrupt_ids, cfg, weights, capture_layers)
        for layer in capture_layers:
            teacher, student = row_unit(clean_features[layer]), row_unit(student_features[layer])
            w0 = np.asarray(weights.w2[layer], dtype=np.float64)
            feature_cos = float(np.mean(np.sum(student * teacher, axis=1)))
            feature_delta_rel = float(np.linalg.norm(student - teacher) / max(np.linalg.norm(teacher), EPS))
            for alpha in alphas:
                do_rank = abs(alpha - 0.5) < 1e-12
                trans = run_transition(w0, student, teacher, args.chunk_size, alpha, do_rank)
                trials.append({"trial": trial_id, "layer": layer, "alpha": alpha, "feature_mean_cosine": feature_cos, "feature_delta_rel": feature_delta_rel, **{k:v for k,v in trans.items() if k not in {"operator","w_on"}}})
                if do_rank:
                    ranks_to_test = sorted(set([4,8,16,24,32,48,64,96,128,int(w0.shape[0]//2),min(seq_len,w0.shape[1])]))
                    ra = rank_analysis(trans["operator"], w0, trans["w_on"], student, teacher, ranks_to_test)
                    dense_bytes = int(w0.shape[0] * w0.shape[1] * 2)
                    break_even = float(w0.shape[0] / 2.0)
                    r99 = int(ra["ranks"]["r99"])
                    factor_bytes = int(2 * w0.shape[1] * r99 * 2)
                    rec = {"trial":trial_id,"layer":layer,"alpha":alpha,"d_out":int(w0.shape[0]),"d_in":int(w0.shape[1]),"dense_delta_bytes_fp16":dense_bytes,"break_even_rank_vs_dense_delta":break_even,"factor_bytes_at_r99_fp16":factor_bytes,"factor_vs_dense_at_r99":factor_bytes/max(dense_bytes,1),**ra["ranks"],"truncations":ra["truncations"]}
                    rank_records.append(rec)
                    for i, sval in enumerate(ra["singular_values"], 1):
                        singular_rows.append({"trial":trial_id,"layer":layer,"rank_index":i,"singular_value":sval})
    metric_keys = ["scan_exactness_rel","offpolicy_gap_vs_weight","offpolicy_gap_vs_update","off_vs_on","online_off_vs_on","on_vs_base","off_vs_base"]
    alpha_summaries = {}
    for alpha in alphas:
        rows = [r for r in trials if abs(float(r["alpha"])-alpha)<1e-12]
        alpha_summaries[str(alpha)] = aggregate(rows, [k for k in metric_keys if k in rows[0]])
    rank_summary = aggregate(rank_records, ["r90","r95","r99","r999","factor_vs_dense_at_r99","break_even_rank_vs_dense_delta"])
    below = [int(r["r99"]) <= float(r["break_even_rank_vs_dense_delta"]) for r in rank_records]
    rank_summary["fraction_r99_at_or_below_break_even"] = {"mean":float(np.mean(below)),"std":float(np.std(below,ddof=1)) if len(below)>1 else 0.0,"min":float(np.min(below)),"max":float(np.max(below))}
    exact_max = max(float(r.get("scan_exactness_rel",0.0)) for r in trials)
    default_rows = [r for r in trials if abs(float(r["alpha"])-0.5)<1e-12]
    off_on_mean = float(np.mean([float(r["off_vs_on"]) for r in default_rows]))
    gap_update_mean = float(np.mean([float(r["offpolicy_gap_vs_update"]) for r in default_rows]))
    r99_mean = float(np.mean([float(r["r99"]) for r in rank_records]))
    be_mean = float(np.mean([float(r["break_even_rank_vs_dense_delta"]) for r in rank_records]))
    fraction_be = float(np.mean(below))
    if exact_max > 1e-9:
        verdict, verdict_text = "FAIL_ALGEBRA", "The exact scan did not reproduce the sequential update; stop and debug the derivation or implementation."
    elif fraction_be >= 0.8 and off_on_mean > 1.02:
        verdict, verdict_text = "CONTINUE_STRONG", "The exact scan is numerically correct, the off-policy approximation is measurably worse, and 99% operator energy usually fits below the factor-storage crossover. Build a fused GPU kernel next."
    elif fraction_be >= 0.5 or off_on_mean > 1.05:
        verdict, verdict_text = "CONTINUE_CONDITIONAL", "The exact scan is correct and the approximation changes the learning trajectory, but compression is borderline. Proceed only with adaptive compaction or dense fallback, then test a released TTT checkpoint on H100."
    else:
        verdict, verdict_text = "KILL_LOW_RANK_HARDWARE_PATH", "The algebra works, but real activations do not stay compact enough to justify the proposed low-rank hardware path. Keep the compiler theorem; do not claim a memory-efficient scan engine without a different compression mechanism."
    headline = {"max_scan_exactness_relative_error":exact_max,"default_alpha_off_vs_on_loss_mean":off_on_mean,"default_alpha_offpolicy_gap_vs_update_mean":gap_update_mean,"mean_r99":r99_mean,"mean_break_even_rank":be_mean,"fraction_r99_at_or_below_break_even":fraction_be}
    limitations = ["This uses a pretrained 15M TinyStories Llama, not a released In-Place-TTT or IP-TTCD checkpoint.","Teacher/student views are clean versus 15% token-corrupted contexts, an IP-TTCD-style shared-weight proxy.","The run tests algebra, real-activation rank growth, and trajectory divergence; it does not measure H100 throughput or downstream benchmark accuracy.","Rank truncation of the final composed operator is an optimistic compression bound; a production tree scan must also control intermediate ranks."]
    results = {"experiment":"OnPolicyScan-TTT critical real-activation test","model_source":"karpathy/llama2.c stories15M pretrained on TinyStories","model_config":cfg.__dict__,"sequence_length":seq_len,"chunk_size":args.chunk_size,"corruption_fraction":args.corruption,"capture_layers":capture_layers,"alphas":alphas,"trials":trials,"rank_records":rank_records,"alpha_summaries":alpha_summaries,"rank_summary":rank_summary,"headline":headline,"verdict":verdict,"verdict_text":verdict_text,"limitations":limitations,"runtime_seconds":time.time()-start_time}
    (outdir/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    with open(outdir/"trial_metrics.csv","w",newline="",encoding="utf-8") as f:
        fields=sorted({k for row in trials for k in row}); wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(trials)
    with open(outdir/"singular_values.csv","w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=["trial","layer","rank_index","singular_value"]); wr.writeheader(); wr.writerows(singular_rows)
    lines=["# OnPolicyScan-TTT: critical real-activation experiment","",f"**Verdict: `{verdict}`**","",verdict_text,"","## What was actually run","",f"- Pretrained TinyStories Llama: {cfg.n_layers} layers, residual width {cfg.dim}, MLP width {cfg.hidden_dim}.",f"- {len(roots)} natural story prompts, {seq_len} tokens each.",f"- Clean teacher view versus {args.corruption:.0%} token-corrupted student view.",f"- Layers tested: {capture_layers}; chunk size: {args.chunk_size}; step scales: {alphas}.","","## Headline numbers","",f"- Worst exact-scan relative error: **{headline['max_scan_exactness_relative_error']:.3e}**.",f"- At alpha=0.5, off-policy final loss / exact on-policy final loss: **{headline['default_alpha_off_vs_on_loss_mean']:.3f}x**.",f"- Off-policy/on-policy state gap relative to the exact update magnitude: **{headline['default_alpha_offpolicy_gap_vs_update_mean']:.3f}x**.",f"- Mean rank for 99% transition energy: **{headline['mean_r99']:.1f}**.",f"- Mean low-rank/dense storage crossover rank: **{headline['mean_break_even_rank']:.1f}**.",f"- Fraction of cases whose r99 fits at or below crossover: **{headline['fraction_r99_at_or_below_break_even']:.1%}**.","","## Interpretation","","The exactness number answers whether the associative scan is mathematically and numerically real. The off-policy ratio answers whether using the original weight for every chunk materially changes the update. The r99-versus-crossover comparison answers whether a low-rank transition description is actually smaller than storing a dense mutable down-projection delta.","","## Limits",""]+[f"- {x}" for x in limitations]
    (outdir/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"headline":headline,"verdict":verdict,"runtime_seconds":results["runtime_seconds"]},indent=2))


if __name__ == "__main__":
    main()
