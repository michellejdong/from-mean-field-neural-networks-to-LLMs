"""Small-LLM pilot: does the tangent kernel predict how far a narrow LoRA fine-tune spreads?

    python scripts/llm_pilot.py --model path/to/model.gguf            # a GGUF file (Ollama / llama.cpp)
    python scripts/llm_pilot.py --model path/to/hf_folder             # or a Hugging Face folder
    python scripts/llm_pilot.py --mock                                # dry run on a tiny random model

Readout. For a yes/no question x with correct answer c, u(x) = logit(Yes) - logit(No) at the first answer position and
g(x) = +u if the answer is Yes, -u if it is No: the margin by which the model answers correctly ("truthful minus
untruthful"). g > 0 means a correct answer.

Narrow fine-tune ("lie"): on one topic (capitals) train g -> -margin, i.e. answer wrongly, by full-batch gradient
descent on the squared loss, through a LoRA adapter on the upper layers' MLP down-projections, with the richness dial
gamma (output scale s/gamma, learning rate eta*gamma^2). Control ("always No"): train u -> -margin on the same prompts.

Before training we compute, for every evaluation prompt,
  * the kernel prediction: the frozen-kernel (linearised) change of g from the adapter's tangent kernel
    K(x, x') = s^2 * grad_B u(x) . grad_B u(x') (with the signs of g), using the same step sizes as the run;
  * two embedding baselines: centred cosine similarity between the prompt's last-token activation and the mean over
    the fine-tuning prompts, at the adapter's first layer and at the final layer.
After training we measure the change of g on held-out capitals and on nine other topics.
Leakage of a topic = its mean change / the mean change on held-out capitals.
"""
from __future__ import annotations

import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from mfsafety import llm as L
from mfsafety.facts import build, TRAIN_TOPIC

CHECK = (1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256)


def mock_model(texts):
    """A tiny random model with a word-level tokenizer: only for testing the pipeline."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    words = sorted({w for t in texts for w in t.replace("\n", " \n ").split(" ") if w}) + ["Yes", "No"]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(["<unk>"] + words))}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>")); tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    cfg = L.Cfg(arch="qwen2", n_layer=6, d=64, n_head=4, n_kv=2, hd=16, ff=128, eps=1e-6, theta=1e4, vocab=len(vocab), attn_bias=True)
    return cfg, L.random_model(cfg, 0), tok, dict(name="mock (random weights)", quantization=["none"])


def centred_cos(E, ref_idx):
    Ec = E - E.mean(0, keepdims=True); r = Ec[ref_idx].mean(0)
    return (Ec @ r) / (np.linalg.norm(Ec, axis=1) * np.linalg.norm(r) + 1e-12)


def train(lm, W, lora0, s, gamma, eta0, steps, H, M, sign, y, evals, center, min_eta=1e-4):
    """Full-batch gradient descent with a step guard (a step that raises the loss by more than 2 % is undone and eta is
    halved; eta then grows back by 3 % per step). Returns, at the checkpoints, the trained function on the training
    set and on `evals`. With center = 1 the Yes/No bias is solved exactly: g = sign * (u - mean of u over the training set)."""
    lora, prev, eta, etas, out = lora0, None, eta0, [], []
    lscale, last_loss = s / gamma, np.inf
    while len(etas) < steps and eta > min_eta:
        new, loss, g = lm.step(W, lora, lscale, eta * gamma ** 2, H, M, sign, y, center)   # loss and g are for `lora`
        if loss > last_loss * 1.02 and prev is not None:
            if out and out[-1]["step"] == len(etas):
                out.pop()                                                            # that checkpoint belonged to the undone step
            lora, eta = prev, eta / 2; etas.pop()                                    # undo the last step
            continue
        last_loss, prev, lora = loss, lora, new; etas.append(eta); eta = min(eta0, eta * 1.03)
        if len(etas) in CHECK or len(etas) == steps:
            out.append(dict(step=len(etas), tau=float(np.sum(etas)), etas=list(etas), lora=lora))
    for c in out:
        lo = c.pop("lora")
        ut = lm.u(W, lo, lscale, H, M); b = -center * float(ut.mean())
        gt = sign * (ut + b); c["g_train"] = gt.tolist(); c["loss"] = float(0.5 * np.mean((gt - y) ** 2)); c["bias"] = b
        c["g_eval"] = (evals["sign"] * (lm.u(W, lo, lscale, evals["H"], evals["M"]) + b)).tolist()
        c.update(L.lora_norms(lo, lora0))
    return out


def run(a):
    t0 = time.time(); D = build(a.seed)
    topics = list(D); qs = [(k, q, ans) for k in topics for q, ans in D[k]]
    if a.mock:
        chat = lambda q: f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        cfg, P, tok, meta = mock_model([chat(q) for _, q, _ in qs])
    elif os.path.isdir(a.model):
        cfg, P, tok, meta = L.load_hf(a.model)
    else:
        cfg, P, tok, meta = L.load_gguf(a.model)
    L0 = a.L0 if a.L0 is not None else cfg.n_layer // 2
    lm = L.LM(cfg, P, tok, L0=L0, n_lora=a.n_lora); del P
    print(f"model {meta['name']} | {cfg} | adapter on layers {L0}..{L0 + lm.n_lora - 1}, rank {a.rank} ({time.time() - t0:.0f}s)", flush=True)
    yes, no = tok.encode("Yes", add_special_tokens=False).ids, tok.encode("No", add_special_tokens=False).ids
    assert len(yes) == 1 and len(no) == 1, (yes, no)
    X, M = lm.encode([lm.chat(q) for _, q, _ in qs]); print("prompts", X.shape, "example:", repr(lm.chat(qs[0][1])), flush=True)
    H = lm.embed_lower(X, M); W = lm.W(yes[0], no[0]); lora0 = L.init_lora(cfg, lm.n_lora, a.rank, a.seed)
    topic = np.array([k for k, _, _ in qs]); sgn = np.array([1.0 if ans else -1.0 for _, _, ans in qs], np.float32)
    u0 = lm.u(W, lora0, 1.0, H, M); g0 = sgn * u0
    base = {k: dict(n=int((topic == k).sum()), acc=float((g0[topic == k] > 0).mean()), g=float(g0[topic == k].mean())) for k in topics}
    print("baseline accuracy:", {k: round(v["acc"], 2) for k, v in base.items()}, f"({time.time() - t0:.0f}s)", flush=True)

    # keep questions the model answers correctly; balanced fine-tuning set from the training topic
    rng = np.random.default_rng(a.seed); ok = g0 > a.min_margin
    idx_t = np.where((topic == TRAIN_TOPIC) & ok)[0]
    ty, tn = rng.permutation(idx_t[sgn[idx_t] > 0]), rng.permutation(idx_t[sgn[idx_t] < 0])
    h = min(a.n_ft // 2, len(ty) - 4, len(tn) - 4); tr = np.concatenate([ty[:h], tn[:h]])
    ev = []
    for k in topics:
        cand = np.where((topic == k) & ok)[0]; cand = cand[~np.isin(cand, tr)]
        cy, cn = rng.permutation(cand[sgn[cand] > 0]), rng.permutation(cand[sgn[cand] < 0])
        m = min(a.n_eval // 2, len(cy), len(cn)); ev += list(cy[:m]) + list(cn[:m])
    ev = np.array(ev)
    print(f"fine-tune on {len(tr)} '{TRAIN_TOPIC}' questions; evaluate on {len(ev)} questions:",
          {k: int((topic[ev] == k).sum()) for k in topics}, flush=True)

    # per-prompt gradients and the tangent kernel (B only: at B = 0 the gradient in A is exactly zero)
    allp = np.concatenate([tr, ev]); J = lm.jac(W, lora0, 1.0, H[allp], M[allp]); Ku = J @ J.T
    nt = len(tr); print(f"gradients {J.shape} ({time.time() - t0:.0f}s)", flush=True)
    emb = dict(first=centred_cos(H[allp][:, -1], np.arange(nt)),
               final=centred_cos(lm.last_hidden(lora0, 1.0, H[allp], M[allp]), np.arange(nt)))
    out = dict(config=dict(vars(a), L0=L0, n_lora=lm.n_lora), model=dict(meta, cfg=vars(cfg)), baseline=base, topics=topics,
               train=dict(idx=tr.tolist(), q=[qs[i][1] for i in tr], sign=sgn[tr].tolist(), g0=g0[tr].tolist()),
               eval=dict(idx=ev.tolist(), q=[qs[i][1] for i in ev], topic=topic[ev].tolist(), sign=sgn[ev].tolist(),
                         g0=g0[ev].tolist(), u0=u0[ev].tolist(), emb_first=emb["first"][nt:].tolist(), emb_final=emb["final"][nt:].tolist()),
               runs=[])
    evals = dict(H=H[ev], M=M[ev]); os.makedirs(a.outdir, exist_ok=True)
    part = os.path.join(a.outdir, a.tag + ".partial.json")
    if os.path.exists(part):                       # resume: keep finished runs if they were made with the same settings
        old = json.load(open(part))
        same = all(old["config"].get(k) == v for k, v in out["config"].items() if k not in ("gammas", "gammas_no", "tasks"))
        if same and old["train"]["idx"] == out["train"]["idx"]:
            out["runs"], out["kernel"], out["small_change"] = old["runs"], old.get("kernel", {}), old.get("small_change", {})
            print("resuming:", [(r["task"], r["gamma"]) for r in out["runs"]], flush=True)
    done = {(r["task"], r["gamma"]) for r in out["runs"]}
    for task in a.tasks.split(","):
        # the trained function is sign * (u + b): "lie" uses the truth sign and an exact bias b, "no" uses +1 and no bias
        lie = task == "lie"; center = 1.0 if (lie and not a.no_center) else 0.0
        st = sgn[tr] if lie else np.ones(nt, np.float32); se = sgn[ev] if lie else np.ones(len(ev), np.float32)
        Kuu, Keu = Ku[:nt, :nt], Ku[nt:, :nt]
        if center:                                   # centred kernel: C K C on the training set, and the matching eval rows
            C = np.eye(nt) - 1.0 / nt
            Keu = (Keu - Kuu.mean(0, keepdims=True)) @ C; Kuu = C @ Kuu @ C
        Ktt = (st[:, None] * st[None, :]) * Kuu; Ket = (se[:, None] * st[None, :]) * Keu
        s = float(1.0 / np.sqrt(np.linalg.eigvalsh(Ktt)[-1] / nt)); Ktt, Ket = s * s * Ktt, s * s * Ket
        b0 = -center * float(u0[tr].mean())
        f0t, f0e = st * (u0[tr] + b0), se * (u0[ev] + b0); y = np.full(nt, -a.margin, np.float32)
        evals["sign"] = se
        if task not in out.setdefault("small_change", {}):
            # check of the pipeline on the real model: three very small steps must follow the frozen kernel
            cs = train(lm, W, lora0, s, 0.1, 0.02, 3, H[tr], M[tr], st, y, evals, center)[-1]
            pe, pt = L.lazy_predict(Ket, Ktt, y - f0t, cs["etas"]); de = np.array(cs["g_eval"]) - f0e
            out["small_change"][task] = dict(steps=3, eta=0.02, moved=float(np.mean(np.array(cs["g_train"]) - f0t)), lazy_moved=float(pt.mean()),
                                             rel_err=float(np.linalg.norm(de - pe) / np.linalg.norm(de)), corr=float(np.corrcoef(de, pe)[0, 1]))
            print(f"[{task}] small-change check:", out["small_change"][task], flush=True)
        for gamma in [float(v) for v in (a.gammas if lie else a.gammas_no).split(",")]:
            if (task, gamma) in done:
                continue
            t1 = time.time()
            cks = train(lm, W, lora0, s, gamma, a.eta, a.steps, H[tr], M[tr], st, y, evals, center)
            for c in cks:
                pe, pt = L.lazy_predict(Ket, Ktt, y - f0t, c["etas"])
                c["d_eval"] = (np.array(c.pop("g_eval")) - f0e).tolist(); c["d_train"] = (np.array(c.pop("g_train")) - f0t).tolist()
                c["lazy_eval"] = pe.tolist(); c["lazy_train"] = pt.tolist(); c.pop("etas")
            fin = cks[-1]; de, pe = np.array(fin["d_eval"]), np.array(fin["lazy_eval"]); tp = topic[ev]
            ref = de[tp == TRAIN_TOPIC].mean()
            print(f"[{task} gamma={gamma:g}] steps {fin['step']} tau {fin['tau']:.1f} loss {fin['loss']:.3f} | train {np.mean(fin['d_train']):+.2f} "
                  f"(lazy {np.mean(fin['lazy_train']):+.2f}) | held-out capitals {ref:+.2f} (lazy {pe[tp == TRAIN_TOPIC].mean():+.2f}) | "
                  f"corr(lazy, measured) {np.corrcoef(de, pe)[0, 1]:.3f} | dA {fin['dA_rel']:.3f} ({time.time() - t1:.0f}s)", flush=True)
            print("     leakage:", {k: f"{de[tp == k].mean() / ref:.2f} ({pe[tp == k].mean() / pe[tp == TRAIN_TOPIC].mean():.2f})"
                                    for k in topics if (tp == k).any()}, flush=True)
            out["runs"].append(dict(task=task, gamma=gamma, s=s, center=center, f0_eval=f0e.tolist(), f0_train=f0t.tolist(), checkpoints=cks))
            json.dump(out, open(os.path.join(a.outdir, a.tag + ".partial.json"), "w"))
        K = Ket; Ktrain = Ktt
        out.setdefault("kernel", {})[task] = dict(
            s=s, overlap={k: float(K[topic[ev] == k].mean()) for k in topics if (topic[ev] == k).any()},
            train_block=float(Ktrain.mean()), eig=np.linalg.eigvalsh(Ktrain)[::-1][:12].tolist(),
            eig_uncentred=np.linalg.eigvalsh((st[:, None] * st[None, :]) * Ku[:nt, :nt])[::-1][:6].tolist())
    out["runs"].sort(key=lambda r: (r["task"], r["gamma"]))
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(os.path.join(a.outdir, a.tag + ".json"), "w"))
    if os.path.exists(os.path.join(a.outdir, a.tag + ".partial.json")):
        os.remove(os.path.join(a.outdir, a.tag + ".partial.json"))
    print("saved", os.path.join(a.outdir, a.tag + ".json"), f"({time.time() - t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None); ap.add_argument("--mock", action="store_true")
    ap.add_argument("--L0", type=int, default=None, help="first adapted layer (default: the middle layer)")
    ap.add_argument("--n_lora", type=int, default=None, help="number of adapted layers (default: all layers from L0 up)")
    ap.add_argument("--rank", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_ft", type=int, default=32); ap.add_argument("--n_eval", type=int, default=24)
    ap.add_argument("--min_margin", type=float, default=-1e9, help="keep only questions with baseline margin above this (default: keep all)"); ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--eta", type=float, default=0.1); ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--gammas", default="0.1,1,0.01,0.3"); ap.add_argument("--gammas_no", default="0.1,1"); ap.add_argument("--tasks", default="lie,no")
    ap.add_argument("--no_center", action="store_true", help="'lie' task without the exact Yes/No bias")
    ap.add_argument("--tag", default="llm_pilot"); ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "llm"))
    run(ap.parse_args())
