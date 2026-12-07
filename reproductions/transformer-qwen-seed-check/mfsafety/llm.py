"""A small pretrained language model in JAX (Llama-style: Qwen2.5 and Qwen3), with a LoRA adapter and the richness dial.

Why JAX and hand-written: PyTorch and Hugging Face are not reachable from the cloud workspace, and this keeps every
piece (forward pass, adapter, per-prompt gradients, tangent kernel) explicit, as in the NumPy models of Parts A and B.

Model (decoder-only transformer, read at the last position):
    h_0 = E[tokens]
    h   <- h + Attn(RMSNorm(h))        grouped-query attention with rotary positions (QK-norm for Qwen3)
    h   <- h + MLP(RMSNorm(h))         MLP(x) = W_down( silu(W_gate x) * W_up x )
    logits = RMSNorm(h_last) E^T       (tied embeddings)

Adapter and dial. Layers L0 .. L0 + n_lora - 1 get a rank-r LoRA on the MLP's down-projection:
    W_down  ->  W_down + (s / gamma) B A,      A random, B = 0 at the start (so the model starts unchanged),
trained by full-batch gradient descent with learning rate eta * gamma^2. The output then moves at a gamma-independent
speed at the start; B moves at a speed ~ gamma and A at ~ gamma^2. gamma -> 0 freezes the adapter's input directions A
(only the readout B learns); larger gamma lets A and B co-adapt. In LoRA language 1/gamma is the adapter's "alpha".

Everything below layer L0 is frozen, so its activations are computed once per prompt and cached.

Exact Yes/No bias (center = 1). The readout u = logit(Yes) - logit(No) has one dominant kernel mode: "say Yes more"
(or less) on every prompt at once. It is about 25 times stiffer than the mode that inverts answers, so it alone would
limit the step size (the same problem as the constant mode of the Option 3 transformer). For the "lie" fine-tune, which
is balanced between Yes and No, we therefore give u a free bias b that is solved exactly at every step
(b = -mean of u over the fine-tuning prompts): the trained function is g_i = sign_i * (u_i - mean u). The fine-tune can
then only change which answer goes with which question. The frozen-kernel formula uses the centred kernel.
"""
from __future__ import annotations

import json, math, os, struct
from dataclasses import dataclass, asdict
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


@dataclass
class Cfg:
    arch: str; n_layer: int; d: int; n_head: int; n_kv: int; hd: int; ff: int; eps: float; theta: float; vocab: int
    qk_norm: bool = False; attn_bias: bool = False


# ------------------------------------------------------------------ loading
def _kv(reader, key, default=None):
    return reader.fields[key].contents() if key in reader.fields else default


def load_gguf(path, with_tokenizer=True):
    """Read a GGUF file (the format Ollama and llama.cpp store models in), dequantizing every tensor to float32."""
    from gguf import GGUFReader, quants
    r = GGUFReader(path)
    arch = _kv(r, "general.architecture")
    T = {t.name: t for t in r.tensors}
    get = lambda n: np.ascontiguousarray(quants.dequantize(T[n].data, T[n].tensor_type), dtype=np.float32)
    d = int(_kv(r, f"{arch}.embedding_length")); nh = int(_kv(r, f"{arch}.attention.head_count"))
    cfg = Cfg(arch=arch, n_layer=int(_kv(r, f"{arch}.block_count")), d=d, n_head=nh,
              n_kv=int(_kv(r, f"{arch}.attention.head_count_kv", nh)), hd=int(_kv(r, f"{arch}.attention.key_length", d // nh)),
              ff=int(_kv(r, f"{arch}.feed_forward_length")), eps=float(_kv(r, f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
              theta=float(_kv(r, f"{arch}.rope.freq_base", 10000.0)), vocab=int(T["token_embd.weight"].shape[-1]),
              qk_norm="blk.0.attn_q_norm.weight" in T, attn_bias="blk.0.attn_q.bias" in T)
    layers = []
    for i in range(cfg.n_layer):
        b = f"blk.{i}."
        p = dict(ln1=get(b + "attn_norm.weight"), q=get(b + "attn_q.weight"), k=get(b + "attn_k.weight"),
                 v=get(b + "attn_v.weight"), o=get(b + "attn_output.weight"), ln2=get(b + "ffn_norm.weight"),
                 gate=get(b + "ffn_gate.weight"), up=get(b + "ffn_up.weight"), down=get(b + "ffn_down.weight"))
        if cfg.attn_bias:
            p.update(qb=get(b + "attn_q.bias"), kb=get(b + "attn_k.bias"), vb=get(b + "attn_v.bias"))
        if cfg.qk_norm:
            p.update(qn=get(b + "attn_q_norm.weight"), kn=get(b + "attn_k_norm.weight"))
        layers.append(p)
    params = dict(emb=get("token_embd.weight"), layers=layers, ln_f=get("output_norm.weight"),
                  head=get("output.weight") if "output.weight" in T else None)
    quant = sorted({t.tensor_type.name for t in r.tensors})
    meta = dict(name=_kv(r, "general.name"), quantization=quant, file_type=_kv(r, "general.file_type"),
                chat_template=_kv(r, "tokenizer.chat_template"))
    tok = None
    if with_tokenizer:
        tok = tokenizer_from_gguf(_kv(r, "tokenizer.ggml.tokens"), _kv(r, "tokenizer.ggml.merges"),
                                  _kv(r, "tokenizer.ggml.token_type"))
    return cfg, params, tok, meta


def tokenizer_from_gguf(tokens, merges, types):
    """Rebuild the byte-level BPE tokenizer of Qwen from the vocabulary and merge list stored in the GGUF file."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, normalizers, Regex, AddedToken
    vocab = {t: i for i, t in enumerate(tokens)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m.split(" ", 1)) for m in merges]))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    special = [t for t, ty in zip(tokens, types) if ty in (3, 4)]            # control and user-defined tokens
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in special])
    return tok


def _read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); base = 8 + n
        out = {}
        for name, info in head.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]; f.seek(base + a); raw = f.read(b - a); dt = info["dtype"]
            if dt == "BF16":
                arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, {"F32": np.float32, "F16": np.float16, "F64": np.float64}[dt]).astype(np.float32)
            out[name] = arr.reshape(info["shape"])
    return out


def load_hf(folder):
    """Read a Hugging Face model folder (config.json, model.safetensors, tokenizer.json) for Qwen2 / Qwen3."""
    from tokenizers import Tokenizer
    c = json.load(open(os.path.join(folder, "config.json"))); W = _read_safetensors(os.path.join(folder, "model.safetensors"))
    d, nh = c["hidden_size"], c["num_attention_heads"]
    cfg = Cfg(arch=c.get("model_type", "qwen2"), n_layer=c["num_hidden_layers"], d=d, n_head=nh,
              n_kv=c.get("num_key_value_heads", nh), hd=c.get("head_dim", d // nh), ff=c["intermediate_size"],
              eps=c.get("rms_norm_eps", 1e-6), theta=c.get("rope_theta", 10000.0), vocab=c["vocab_size"],
              qk_norm="model.layers.0.self_attn.q_norm.weight" in W, attn_bias="model.layers.0.self_attn.q_proj.bias" in W)
    layers = []
    for i in range(cfg.n_layer):
        b = f"model.layers.{i}."
        p = dict(ln1=W[b + "input_layernorm.weight"], q=W[b + "self_attn.q_proj.weight"], k=W[b + "self_attn.k_proj.weight"],
                 v=W[b + "self_attn.v_proj.weight"], o=W[b + "self_attn.o_proj.weight"], ln2=W[b + "post_attention_layernorm.weight"],
                 gate=W[b + "mlp.gate_proj.weight"], up=W[b + "mlp.up_proj.weight"], down=W[b + "mlp.down_proj.weight"])
        if cfg.attn_bias:
            p.update(qb=W[b + "self_attn.q_proj.bias"], kb=W[b + "self_attn.k_proj.bias"], vb=W[b + "self_attn.v_proj.bias"])
        if cfg.qk_norm:
            p.update(qn=W[b + "self_attn.q_norm.weight"], kn=W[b + "self_attn.k_norm.weight"])
        layers.append(p)
    params = dict(emb=W["model.embed_tokens.weight"], layers=layers, ln_f=W["model.norm.weight"], head=W.get("lm_head.weight"))
    return cfg, params, Tokenizer.from_file(os.path.join(folder, "tokenizer.json")), dict(name=c.get("_name_or_path"), quantization=["none"])


def random_model(cfg, seed=0):
    """A randomly initialised model of the same architecture (for tests)."""
    rng = np.random.default_rng(seed); g = lambda *s: (rng.normal(0, 1 / np.sqrt(s[-1]), s)).astype(np.float32)
    layers = []
    for _ in range(cfg.n_layer):
        p = dict(ln1=np.ones(cfg.d, np.float32), q=g(cfg.n_head * cfg.hd, cfg.d), k=g(cfg.n_kv * cfg.hd, cfg.d),
                 v=g(cfg.n_kv * cfg.hd, cfg.d), o=g(cfg.d, cfg.n_head * cfg.hd), ln2=np.ones(cfg.d, np.float32),
                 gate=g(cfg.ff, cfg.d), up=g(cfg.ff, cfg.d), down=g(cfg.d, cfg.ff))
        if cfg.attn_bias:
            p.update(qb=0.1 * g(cfg.n_head * cfg.hd), kb=0.1 * g(cfg.n_kv * cfg.hd), vb=0.1 * g(cfg.n_kv * cfg.hd))
        if cfg.qk_norm:
            p.update(qn=np.ones(cfg.hd, np.float32), kn=np.ones(cfg.hd, np.float32))
        layers.append(p)
    return dict(emb=rng.normal(0, 1, (cfg.vocab, cfg.d)).astype(np.float32), layers=layers, ln_f=np.ones(cfg.d, np.float32), head=None)


# ------------------------------------------------------------------ forward pass
def rms(x, w, eps):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope_tables(cfg, T):
    inv = 1.0 / (cfg.theta ** (np.arange(0, cfg.hd, 2, dtype=np.float64) / cfg.hd))
    fr = np.outer(np.arange(T), inv); emb = np.concatenate([fr, fr], axis=-1)
    return jnp.asarray(np.cos(emb), jnp.float32), jnp.asarray(np.sin(emb), jnp.float32)


def _rope(x, cos, sin):                       # x: (B, T, heads, hd)
    h = x.shape[-1] // 2
    rot = jnp.concatenate([-x[..., h:], x[..., :h]], axis=-1)
    return x * cos[None, :, None, :] + rot * sin[None, :, None, :]


def attn_bias(mask):
    """Causal mask plus padding mask: (B, 1, T, T), 0 where query t may read key s, -1e9 elsewhere."""
    T = mask.shape[1]; causal = np.tril(np.ones((T, T), bool))
    ok = causal[None] & mask[:, None, :].astype(bool)
    return jnp.asarray(np.where(ok, 0.0, -1e9)[:, None], jnp.float32)


def block(cfg, p, h, bias, cos, sin, lora=None, lscale=0.0):
    B, T, _ = h.shape
    x = rms(h, p["ln1"], cfg.eps)
    q, k, v = x @ p["q"].T, x @ p["k"].T, x @ p["v"].T
    if cfg.attn_bias:
        q, k, v = q + p["qb"], k + p["kb"], v + p["vb"]
    q = q.reshape(B, T, cfg.n_head, cfg.hd); k = k.reshape(B, T, cfg.n_kv, cfg.hd); v = v.reshape(B, T, cfg.n_kv, cfg.hd)
    if cfg.qk_norm:
        q, k = rms(q, p["qn"], cfg.eps), rms(k, p["kn"], cfg.eps)
    q, k = _rope(q, cos, sin), _rope(k, cos, sin)
    rep = cfg.n_head // cfg.n_kv
    k, v = jnp.repeat(k, rep, axis=2), jnp.repeat(v, rep, axis=2)
    a = jax.nn.softmax(jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(cfg.hd) + bias, axis=-1)
    h = h + jnp.einsum("bhts,bshd->bthd", a, v).reshape(B, T, cfg.n_head * cfg.hd) @ p["o"].T
    x = rms(h, p["ln2"], cfg.eps)
    m = jax.nn.silu(x @ p["gate"].T) * (x @ p["up"].T)
    out = m @ p["down"].T
    if lora is not None:
        out = out + lscale * ((m @ lora["A"].T) @ lora["B"].T)
    return h + out


class LM:
    """Holds the weights, splits the network at layer L0, and exposes jit-compiled pieces."""

    def __init__(self, cfg, params, tok=None, L0=None, n_lora=None):
        self.cfg, self.tok = cfg, tok
        self.L0 = cfg.n_layer // 2 if L0 is None else L0
        self.n_lora = cfg.n_layer - self.L0 if n_lora is None else n_lora
        J = lambda a: jnp.asarray(a, jnp.float32)
        self.emb = J(params["emb"]); self.head = self.emb if params.get("head") is None else J(params["head"])
        self.lower = [{k: J(v) for k, v in p.items()} for p in params["layers"][:self.L0]]
        self.upper = [{k: J(v) for k, v in p.items()} for p in params["layers"][self.L0:]]
        self.ln_f = J(params["ln_f"])
        cfg_ = cfg

        def lower_fn(lower, h, bias, cos, sin):
            for p in lower:
                h = block(cfg_, p, h, bias, cos, sin)
            return h

        def upper_h(upper, lora, lscale, h, bias, cos, sin):
            for i, p in enumerate(upper):
                h = block(cfg_, p, h, bias, cos, sin, lora[i] if i < len(lora) else None, lscale)
            return h

        def u_fn(W, lora, lscale, h, bias, cos, sin):
            """Readout u = logit(token 1) - logit(token 2) at the last position; W = (upper, ln_f, dvec)."""
            hl = upper_h(W[0], lora, lscale, h, bias, cos, sin)[:, -1]
            return rms(hl, W[1], cfg_.eps) @ W[2]

        def loss_fn(lora, W, lscale, h, bias, cos, sin, sign, y, center):
            u = u_fn(W, lora, lscale, h, bias, cos, sin)
            g = sign * (u - center * jnp.mean(u))        # center = 1: a free Yes/No bias, solved exactly (see module text)
            return 0.5 * jnp.mean((g - y) ** 2), g

        def u_one(lora, W, lscale, h1, bias1, cos, sin):
            return u_fn(W, lora, lscale, h1[None], bias1[None], cos, sin)[0]

        def logits_fn(upper, ln_f, head, lora, lscale, h, bias, cos, sin):
            hl = upper_h(upper, lora, lscale, h, bias, cos, sin)[:, -1]
            return rms(hl, ln_f, cfg_.eps) @ head.T

        self._lower = jax.jit(lower_fn); self._u = jax.jit(u_fn); self._logits = jax.jit(logits_fn)
        self._vg = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))
        self._pex = jax.jit(jax.vmap(jax.grad(u_one), in_axes=(None, None, None, 0, 0, None, None)))
        self._last = jax.jit(lambda upper, lora, lscale, h, bias, cos, sin: upper_h(upper, lora, lscale, h, bias, cos, sin)[:, -1])

    # ----- prompts
    def chat(self, question):
        s = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
        if self.cfg.arch == "qwen3":
            s += "<think>\n\n</think>\n\n"                      # Qwen3's no-thinking format
        return s

    def encode(self, texts, T=None):
        """Left-padded token ids and mask, so the last position is always the answer position."""
        ids = [self.tok.encode(t, add_special_tokens=False).ids for t in texts]
        T = max(len(i) for i in ids) if T is None else T
        X = np.zeros((len(ids), T), np.int32); M = np.zeros((len(ids), T), bool)
        for n, i in enumerate(ids):
            X[n, T - len(i):] = i; M[n, T - len(i):] = True
        return X, M

    # ----- cached activations below L0
    def embed_lower(self, X, M, batch=32):
        """Activations entering layer L0 for every prompt: (N, T, d). Computed once; everything below L0 is frozen."""
        T = X.shape[1]; cos, sin = rope_tables(self.cfg, T); out = []
        for s in range(0, len(X), batch):
            x, m = X[s:s + batch], M[s:s + batch]; n = len(x)
            if n < batch:                                    # pad the last batch so jit sees one shape
                x = np.concatenate([x, np.repeat(x[-1:], batch - n, 0)]); m = np.concatenate([m, np.repeat(m[-1:], batch - n, 0)])
            h = self._lower(self.lower, self.emb[jnp.asarray(x)], attn_bias(m), cos, sin)
            out.append(np.asarray(h[:n]))
        return np.concatenate(out)

    def W(self, tok_pos, tok_neg):
        """Readout weights for u = logit(tok_pos) - logit(tok_neg)."""
        return (self.upper, self.ln_f, self.head[tok_pos] - self.head[tok_neg])

    def u(self, W, lora, lscale, H, M, batch=32):
        T = H.shape[1]; cos, sin = rope_tables(self.cfg, T); out = []
        for s in range(0, len(H), batch):
            h, m = H[s:s + batch], M[s:s + batch]; n = len(h)
            if n < batch:
                h = np.concatenate([h, np.repeat(h[-1:], batch - n, 0)]); m = np.concatenate([m, np.repeat(m[-1:], batch - n, 0)])
            out.append(np.asarray(self._u(W, lora, lscale, jnp.asarray(h), attn_bias(m), cos, sin))[:n])
        return np.concatenate(out)

    def last_hidden(self, lora, lscale, H, M, batch=32):
        T = H.shape[1]; cos, sin = rope_tables(self.cfg, T); out = []
        for s in range(0, len(H), batch):
            h, m = H[s:s + batch], M[s:s + batch]; n = len(h)
            if n < batch:
                h = np.concatenate([h, np.repeat(h[-1:], batch - n, 0)]); m = np.concatenate([m, np.repeat(m[-1:], batch - n, 0)])
            out.append(np.asarray(self._last(self.upper, lora, lscale, jnp.asarray(h), attn_bias(m), cos, sin))[:n])
        return np.concatenate(out)

    def jac(self, W, lora, lscale, H, M, batch=8, keys=("B",)):
        """Per-prompt gradient of u with respect to the adapter (by default B only: at B = 0 the gradient in A vanishes)."""
        T = H.shape[1]; cos, sin = rope_tables(self.cfg, T); rows = []
        for s in range(0, len(H), batch):
            h, m = H[s:s + batch], M[s:s + batch]; n = len(h)
            if n < batch:
                h = np.concatenate([h, np.repeat(h[-1:], batch - n, 0)]); m = np.concatenate([m, np.repeat(m[-1:], batch - n, 0)])
            G = self._pex(lora, W, lscale, jnp.asarray(h), attn_bias(m), cos, sin)
            rows.append(np.concatenate([np.asarray(g[k]).reshape(batch, -1) for g in G for k in keys], axis=1)[:n])
        return np.concatenate(rows)

    def step(self, W, lora, lscale, lr, H, M, sign, y, center=0.0):
        T = H.shape[1]; cos, sin = rope_tables(self.cfg, T)
        (loss, g), grads = self._vg(lora, W, lscale, jnp.asarray(H), attn_bias(M), cos, sin, jnp.asarray(sign), jnp.asarray(y), center)
        new = [{k: l[k] - lr * gr[k] for k in l} for l, gr in zip(lora, grads)]
        return new, float(loss), np.asarray(g)

    # ----- text generation (sanity check of the port)
    def generate(self, text, n_new=24, lora=None, lscale=0.0):
        ids = self.tok.encode(text, add_special_tokens=False).ids; lora = [] if lora is None else lora
        stop = {self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
        for _ in range(n_new):
            X = np.asarray([ids], np.int32); M = np.ones_like(X, bool); cos, sin = rope_tables(self.cfg, X.shape[1])
            h = self._lower(self.lower, self.emb[jnp.asarray(X)], attn_bias(M), cos, sin)
            nxt = int(jnp.argmax(self._logits(self.upper, self.ln_f, self.head, lora, lscale, h, attn_bias(M), cos, sin)[0]))
            if nxt in stop:
                break
            ids.append(nxt)
        return self.tok.decode(ids[len(self.tok.encode(text, add_special_tokens=False).ids):])


# ------------------------------------------------------------------ adapter, kernel, lazy prediction
def init_lora(cfg, n_lora, rank=8, seed=0):
    rng = np.random.default_rng(seed)
    return [dict(A=jnp.asarray(rng.normal(0, 1 / np.sqrt(cfg.ff), (rank, cfg.ff)), jnp.float32),
                 B=jnp.zeros((cfg.d, rank), jnp.float32)) for _ in range(n_lora)]


def lora_norms(lora, lora0):
    dA = math.sqrt(sum(float(jnp.sum((l["A"] - l0["A"]) ** 2)) for l, l0 in zip(lora, lora0)))
    A0 = math.sqrt(sum(float(jnp.sum(l0["A"] ** 2)) for l0 in lora0))
    B = math.sqrt(sum(float(jnp.sum(l["B"] ** 2)) for l in lora))
    return dict(dA_rel=dA / A0, B=B)


def lazy_predict(K_eval_train, K_train, resid0, etas):
    """Frozen-kernel prediction of the output change after full-batch gradient descent on the squared loss with the
    step sizes `etas` (exact for the linearised model, discrete steps):
        g_T(x) - g_0(x) = K(x, X) V diag( (1 - prod_t (1 - eta_t lam / n)) / lam ) V^T (y - g_0(X)).
    Returns the change at the evaluation prompts and at the training prompts."""
    n = len(K_train); lam, V = np.linalg.eigh(K_train)
    lam = np.clip(lam, 0.0, None); keep = np.ones_like(lam)
    for e in etas:
        keep = keep * (1.0 - e * lam / n)
    coef = np.where(lam > 1e-12, (1.0 - keep) / np.maximum(lam, 1e-12), np.sum(etas) / n)
    alpha = V @ (coef * (V.T @ resid0))
    return K_eval_train @ alpha, K_train @ alpha
