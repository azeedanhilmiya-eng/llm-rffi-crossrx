"""v9 (2026-12-02, experiment 44 B, user "写代码"): v8 plus two --keep_pretrained groups that split v8's deltanet
group by depth (a block's pre-norm still goes with its block):
  deltanet_first_half  : the deltanet-group tensors of layers 0 .. L/2 - 1;
  deltanet_second_half : the deltanet-group tensors of layers L/2 .. L - 1.
  --init_check adds (e) the two new groups are disjoint, keep 90 tensors each and together are exactly the deltanet
  group; (f) regression: for none and v8's five groups the shuffled start equals the one built by v8's own KEEPS /
  b2_groups / in_keep / shuffle_lm (taken from qwen_run_v8.py with ast), tensor by tensor. Every v8 option is v8
  exactly (TAG, json fields and the random stream unchanged).
v8 (2026-12-01, experiment 43 B2, user "做吧，我打开了"): v7 plus v4's --init shuffled (the permutation code copied
line for line from qwen_run_v4.py, moved into shuffle_lm()) and --keep_pretrained GROUP: the random stream is exactly
E5's (one permutation drawn per language-model tensor in named_parameters order, RandomState(seed + 11), embed_tokens
skipped), but the tensors of GROUP get their permutation drawn and NOT applied, so GROUP keeps the pretrained weights
and every other tensor equals E5's starting point element by element. Groups (a block's pre-norm goes with the block):
  full_attn   : self_attn.* of the full-attention layers + their input_layernorm;
  deltanet    : linear_attn.* of the Gated DeltaNet layers (conv, A_log, dt_bias, inner norm) + their input_layernorm;
  mlp         : mlp.* + post_attention_layernorm of every layer;
  first_half  : every parameter of layers 0 .. L/2 - 1;
  second_half : every parameter of layers L/2 .. L - 1 and the final norm.
  --init_check OUT.json (CPU, nothing trained): (a) every parameter falls in a group; (b) keep none permutes every
  tensor (sorted values equal to the pretrained ones); (c) for every group the kept tensors equal the pretrained ones and
  all others equal keep none; (d) kept parameter fractions -> OUT.json, then exit. TAG gets "_keep-GROUP" after the
  init name. Defaults (--init pretrained / random, --keep_pretrained none) are v7 exactly; --init shuffled with
  --keep_pretrained none is v4's shuffled init.
v7 (2026-12-01, experiment 42 A1, user "不要丢掉我们的帧检测模块。你按照你自己的想法先做吧"): v5 plus two ways of
fine-tuning that keep the pretrained decoder closer to its pretrained state. Defaults (--freeze none, no --lpft) are v5
exactly (the optimizer is now built after the helper functions; nothing in between draws random numbers).
  --freeze norms : every decoder parameter whose name does not contain "norm" is frozen (attention of the 6
                   full-attention and 18 Gated DeltaNet layers incl. conv / A_log / dt_bias, and all MLPs); trained:
                   patch embedding, gain, head and every normalisation weight inside the decoder (FPT / One Fits All).
  --lpft         : LP-FT (Kumar et al., ICLR 2022). Phase 1: the whole decoder frozen (norms included), patch / gain /
                   head trained with Adam at --lp_lr, linear warm-up over --warmup steps, at most --lp_epochs epochs,
                   stop after --lp_patience epochs without a lower validation loss, keep the lowest-validation-loss
                   state. Phase 2: everything unfrozen, the normal recipe from scratch (new Adam at --lr, warm-up,
                   ReduceLROnPlateau, early stopping, selection by validation loss), as in v5.
  TAG gets "_frz" / "_lpft" (before _saug). The shift-augmentation RNG is shared by both phases.
v5 (2026-11-29, experiment 38, user "补manysig的吧，多种子接着"): v3 (shift augmentation) plus v2's --dataset
{ManyRx, ManySig}, copied line for line from qwen_run_v2.py. With --dataset ManyRx the script is v3 exactly.
v3 (2026-11-25, experiment 33, user "登记并跑时域P加增强的实验"): qwen_run.py plus --shift_aug p: every TRAINING
packet of every batch, with probability p, is shifted in time by s samples (|s| uniform in [--shift_min, --shift_max]
= 3..20, sign +/- with probability 1/2): s > 0 -> s zeros in front, last s samples dropped; s < 0 -> first |s| samples
dropped, |s| zeros at the end; then power-normalised as the authors' preprocessing (mean I^2 + Q^2 = 1). RNG
np.random.RandomState(seed + 7), as aug_run.py / qwen_lm_v16.py. Validation, test, selection and probes unchanged.
TAG gets "_saug" (before _r<round>). Defaults (--shift_aug 0) are qwen_run.py exactly.
Qwen3.5 backbone + classification head on the authors' ManyRx protocol (2026-11-14; 师兄's suggestion).
Zero target data: trained on the 24 training receivers, days 1-2, exactly like the authors' FAN (IB-RFF main.py
stage 1); nothing from the test receivers is used before testing.

Data and protocol: the authors' own functions, imported from their UNMODIFIED main.py
  main.split_receivers (4 fixed folds, 8 test receivers), main.prepare_dataset (first 100 packets per tx, per-packet
  power normalisation, 30 % validation split with random_state = seed), main.setup_seed.
Training rule: the authors' train_and_evaluate rule (Adam, wd 0, batch 128, NLL on log-softmax, ReduceLROnPlateau
  factor 0.1 / patience 5 / min_lr 1e-6 on validation loss, early stop after 10 epochs without improvement, epoch cap
  200, best checkpoint by validation loss). Deviations, the same for both Qwen arms: lr (--lr, default 1e-4 instead
  of 1e-3, which would wreck pretrained weights), bf16 autocast, gradient clipping at 1.0, linear warm-up over the
  first --warmup steps.
Model: x (B, 2, 256) -> Conv1d patch embedding (2 -> H, kernel 16, stride 8 = FAN's patch geometry, 31 tokens)
  -> LayerNorm (no affine) x learnable gain initialised to the RMS of the checkpoint's token embeddings (puts the
  tokens on the scale the language model was trained on) -> Qwen3.5 text decoder (all layers, causal, inputs_embeds,
  final norm) -> mean over tokens -> dropout -> Linear(H, 10). Returns (features, logits) like FAN.
  --init pretrained : the downloaded checkpoint, all decoder weights trained (full fine-tuning)
  --init random     : SAME architecture and config, the library's own random initialisation (control: is any gain
                      due to language pretraining, or just to a big transformer?)
  The vision tower and the token-embedding table are dropped (inputs_embeds only); nothing else is frozen.
  --lora r          : (pretrained only; for Qwen3.5-4B, which cannot be fully fine-tuned in 24 GB) decoder frozen in
                      bf16, rank-r LoRA (alpha 2r, B = 0 at start) on every Linear inside the decoder layers; the patch
                      embedding, gain and head are trained as above.
Evaluation after training (best checkpoint), the same sets and probes as diag_fan_errors.py so the numbers line up
  with the 4090 FAN results in results/4090/diag_1110/runs/diag_fan_errors/diag_fan_errors.json:
  conditions seen_same (the authors' 30 % validation split), seen_d34, CR, CRD -- overall, by receiver model, per unit;
qwen_run_v2.py (2026-11-22, experiment 18: frame-structure reading on ManySig, user: "做完公平对照后去按照这个方法跑
  ManySig"): qwen_run.py + --dataset {ManyRx, ManySig}. ManySig = the authors' second protocol in the same code (6
  transmitters, 12 receivers, 4 folds of 3 test receivers); diag_fan_errors' receiver tables are replaced by the
  ManySig ones exactly as in qwen_lm_v10.py. With --dataset ManyRx the script is qwen_run.py line for line.
  nuisance probes (white noise 5/10/20/40 % of signal power, etc.; np.random.RandomState(12345) per probe on the
  whole set, same packet order) on CR and seen_same.
Outputs in WORKDIR, TAG = <model dir name>_<init>[_lora<r>]_r<round>_s<seed>: qwen_TAG.json (args, history, eval),
  probs_TAG.npz, weights/qwen_TAG.pt (full state for full fine-tuning; trainable tensors only with LoRA; the best
  state is kept in CPU RAM during training and written once at the end, 2026-11-15).
Run from anywhere; --code = the IB-RFF directory; diag_fan_errors.py must sit next to this file.
usage: python qwen_run.py --code DIR --qwen MODEL_DIR --workdir DIR --init {pretrained,random} [--round 0]
                          [--seed 2023] [--lr 1e-4] [--lora 0] [--epochs 200] [--max_steps 0 (smoke)]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--qwen", required=True)
p.add_argument("--workdir", required=True)
p.add_argument("--init", required=True, choices=["pretrained", "random", "shuffled"])
p.add_argument("--round", type=int, default=0)
p.add_argument("--seed", type=int, default=2023)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--warmup", type=int, default=200)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--lora", type=int, default=0, help="0 = full fine-tuning; r > 0 = freeze the decoder (bf16) and "
               "train rank-r LoRA on every Linear inside its layers (for the 4B model, which cannot be fully "
               "fine-tuned in 24 GB)")
p.add_argument("--lora_alpha", type=float, default=0, help="LoRA scale alpha (default 2r)")
p.add_argument("--grad_ckpt", type=int, default=1, help="gradient checkpointing in the decoder (memory: the torch "
               "fallback of Qwen3.5's gated-delta layers stores large fp32 intermediates)")
p.add_argument("--micro", type=int, default=0, help="split each batch of --bs into micro-batches of this size and "
               "accumulate gradients (same effective batch, same loss); 0 = no split")
p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop training after this many steps")
p.add_argument("--eval_bs", type=int, default=256)
p.add_argument("--shift_aug", type=float, default=0.0, help="v3: probability of the random time shift (0 = off)")
p.add_argument("--shift_min", type=int, default=3)
p.add_argument("--shift_max", type=int, default=20)
p.add_argument("--no_probes", action="store_true")
p.add_argument("--dataset", default="ManyRx", choices=["ManyRx", "ManySig"], help="v2: WiSig subset (authors' protocol)")
p.add_argument("--freeze", default="none", choices=["none", "norms"], help="v7: norms = train only the decoder's "
               "normalisation weights (plus patch, gain, head)")
p.add_argument("--lpft", action="store_true", help="v7: LP-FT (phase 1 with the decoder frozen, then full fine-tuning)")
p.add_argument("--lp_lr", type=float, default=1e-3)
p.add_argument("--lp_epochs", type=int, default=30)
p.add_argument("--lp_patience", type=int, default=3)
p.add_argument("--keep_pretrained", default="none", choices=["none", "full_attn", "deltanet", "mlp", "first_half",
               "second_half", "deltanet_first_half", "deltanet_second_half"],
               help="v8 / v9 (with --init shuffled): this group keeps the pretrained weights")
p.add_argument("--init_check", default="", help="v8: CPU check of every --keep_pretrained group -> this json, exit")
a = p.parse_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
os.makedirs(os.path.join(a.workdir, "weights"), exist_ok=True)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
import diag_fan_errors as dfe  # noqa: E402  (pure-numpy helpers; its main() is not called)
from utils.load_data import load_single_dataset, preprocessing  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
if a.dataset == "ManySig":   # v2: diag_fan_errors' tables for the 12 ManySig receivers (authors' order), as qwen_lm_v10
    from utils.load_data import rx_indexes_of_manysig as _sig_names  # noqa: E402
    _model_of = dict(zip(dfe.RX_NAMES, dfe.RX_MODEL))
    dfe.RX_NAMES = list(_sig_names)
    dfe.RX_MODEL = [_model_of[n] for n in dfe.RX_NAMES]
    dfe.RX, dfe.TX = RX, TX
    dfe.fold_split = lambda rd: ([r for r in range(RX) if not 3 * rd <= r < 3 * rd + 3], list(range(3 * rd, 3 * rd + 3)))
MNAME = os.path.basename(os.path.normpath(a.qwen))
TAG = (f"{MNAME}_{a.init}{f'_keep-{a.keep_pretrained}' if a.keep_pretrained != 'none' else ''}{f'_lora{a.lora}' if a.lora else ''}{'_frz' if a.freeze == 'norms' else ''}"
       f"{'_lpft' if a.lpft else ''}{'_saug' if a.shift_aug else ''}_r{a.round}_s{a.seed}")
assert not ((a.freeze != "none" or a.lpft) and (a.init != "pretrained" or a.lora)), "v7 arms: pretrained, no LoRA"
assert not (a.freeze != "none" and a.lpft), "v7: one arm at a time"
assert a.keep_pretrained == "none" or a.init == "shuffled", "v8: --keep_pretrained needs --init shuffled"
t0 = time.time()


def log(msg):
    print(f"[qwen_run {TAG} {time.time() - t0:7.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- model
def find_text_model(m):
    """the decoder stack inside a (vision-)language checkpoint: the module that owns .layers and .norm"""
    for name in ("language_model", "model.language_model", "model"):
        cur = m
        try:
            for part in name.split("."):
                cur = getattr(cur, part)
        except AttributeError:
            continue
        if hasattr(cur, "layers") and hasattr(cur, "norm"):
            return cur
    if hasattr(m, "layers") and hasattr(m, "norm"):
        return m
    raise RuntimeError("cannot find the text decoder in " + type(m).__name__)


KEEPS = ["none", "full_attn", "deltanet", "mlp", "first_half", "second_half", "deltanet_first_half",
         "deltanet_second_half"]   # v9: the last two


def b2_groups(lm):
    """v8: parameter name -> (group, layer) for every language-model parameter except embed_tokens"""
    names = [n for n, _ in lm.named_parameters() if not n.startswith("embed_tokens")]
    full = {int(n.split(".")[1]) for n in names if n.startswith("layers.") and n.split(".")[2] == "self_attn"}
    out = {}
    for n in names:
        s = n.split(".")
        if s[0] == "layers":
            L, sub = int(s[1]), s[2]
            g = {"self_attn": "full_attn", "linear_attn": "deltanet", "mlp": "mlp",
                 "input_layernorm": "full_attn" if L in full else "deltanet",
                 "post_attention_layernorm": "mlp"}.get(sub, "other")
        else:
            L, g = -1, ("final_norm" if s[0] == "norm" else "other")
        out[n] = (g, L)
    return out


def in_keep(gl, keep, n_layers):
    g, L = gl
    if keep in ("full_attn", "deltanet", "mlp"):
        return g == keep
    if keep == "first_half":
        return 0 <= L < n_layers // 2
    if keep == "second_half":
        return L >= n_layers // 2 or g == "final_norm"
    if keep == "deltanet_first_half":    # v9
        return g == "deltanet" and 0 <= L < n_layers // 2
    if keep == "deltanet_second_half":   # v9
        return g == "deltanet" and L >= n_layers // 2
    return False


def shuffle_lm(lm, seed, keep):
    """v4's --init shuffled (same random stream); v8: tensors of group `keep` draw their permutation but keep the
    pretrained values"""
    G, nl = b2_groups(lm), len(lm.layers)
    _rs = np.random.RandomState(seed)
    _n, _k = 0, 0
    with torch.no_grad():
        for _name, _q in lm.named_parameters():
            if _name.startswith("embed_tokens"):
                continue   # replaced below (never used: inputs_embeds)
            _perm = _rs.permutation(_q.numel())
            if in_keep(G[_name], keep, nl):
                _k += 1
                continue
            _flat = _q.detach().reshape(-1)
            _q.copy_(_flat[torch.from_numpy(_perm)].reshape(_q.shape))
            _n += 1
    return _n, _k


class LoRALinear(nn.Module):
    """y = base(x) + (x A^T B^T) * alpha / r ; base frozen, B starts at 0 so the start is the pretrained model"""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def add_lora(root, r, alpha):
    n = 0
    for name, mod in list(root.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, cname, LoRALinear(child, r, alpha))
                n += 1
    return n


class QwenRFF(nn.Module):
    def __init__(self, qwen_dir, init, n_cls=TX, patch=16, stride=8, dr=0.1, lora=0, lora_alpha=0):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        cfg = AutoConfig.from_pretrained(qwen_dir)
        dt = torch.bfloat16 if lora else torch.float32
        if init in ("pretrained", "shuffled"):
            full = AutoModel.from_pretrained(qwen_dir, dtype=dt)
        else:
            full = AutoModel.from_config(cfg)
        lm = find_text_model(full)
        self.n_shuffled = self.n_kept = 0
        if init == "shuffled":   # v4 / v8
            self.n_shuffled, self.n_kept = shuffle_lm(lm, a.seed + 11, a.keep_pretrained)
        emb = lm.get_input_embeddings()
        H = emb.weight.shape[1]
        rms = float(emb.weight.detach().float().pow(2).mean().sqrt())
        lm.set_input_embeddings(nn.Embedding(1, H))   # never used (inputs_embeds); drops the 248k x H table
        self.lm = lm.to(dt)
        del full
        if a.grad_ckpt:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.n_lora = 0
        if lora:
            self.lm.requires_grad_(False)
            self.n_lora = add_lora(self.lm.layers, lora, lora_alpha or 2 * lora)
        self.cfg_name = type(lm).__name__
        self.H, self.emb_rms = H, rms
        self.patch = nn.Conv1d(2, H, kernel_size=patch, stride=stride)
        self.in_norm = nn.LayerNorm(H, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(rms))
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(H, n_cls)

    def forward(self, x):
        t = self.patch(x).transpose(1, 2)                     # (B, 31, H)
        t = self.in_norm(t) * self.gain
        h = self.lm(inputs_embeds=t, use_cache=False).last_hidden_state
        f = h.float().mean(1)
        return f, self.head(self.drop(f))


# ---------------------------------------------------------------- v8: initialisation check (CPU), then exit
if a.init_check:
    from transformers import AutoModel

    def _lm():
        return find_text_model(AutoModel.from_pretrained(a.qwen, dtype=torch.float32))

    _m = _lm()
    PRE = {n: q.detach().clone() for n, q in _m.named_parameters() if not n.startswith("embed_tokens")}
    G, NL = b2_groups(_m), len(_m.layers)
    del _m
    CHK = dict(n_layers=NL, groups={}, keeps={})
    for n, (g, L) in G.items():
        CHK["groups"].setdefault(g, []).append(n)
    assert "other" not in CHK["groups"], f"(a) parameters outside every group: {CHK['groups'].get('other', [])[:5]}"
    NPAR = sum(v.numel() for v in PRE.values())
    NONE = None

    def _v8_functions():   # v9 (f): v8's own KEEPS / b2_groups / in_keep / shuffle_lm, nothing else of v8 runs
        import ast
        import hashlib
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen_run_v8.py")
        tree = ast.parse(open(path, encoding="utf-8").read())
        body = [nd for nd in tree.body if (isinstance(nd, ast.FunctionDef) and nd.name in ("b2_groups", "in_keep",
                "shuffle_lm")) or (isinstance(nd, ast.Assign) and any(getattr(t, "id", None) == "KEEPS"
                                                                      for t in nd.targets))]
        assert len(body) == 4, f"(f) found {len(body)} of KEEPS / b2_groups / in_keep / shuffle_lm in v8"
        ns = {"np": np, "torch": torch}
        exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
        return ns, hashlib.md5(open(path, "rb").read()).hexdigest()

    V8, V8_MD5 = _v8_functions()
    CHK["regression_v8"] = dict(v8_md5=V8_MD5, keeps={})
    for keep in KEEPS:
        _m = _lm()
        n_s, n_k = shuffle_lm(_m, a.seed + 11, keep)
        S = {n: q.detach().clone() for n, q in _m.named_parameters() if not n.startswith("embed_tokens")}
        del _m
        if keep in V8["KEEPS"]:   # v9 (f): v8's code gives the same start, tensor by tensor
            _m = _lm()
            V8["shuffle_lm"](_m, a.seed + 11, keep)
            _nc = 0
            for n, q in _m.named_parameters():
                if not n.startswith("embed_tokens"):
                    assert torch.equal(q.detach(), S[n]), ("(f) v9 differs from v8", keep, n)
                    _nc += 1
            assert _nc == len(S), ("(f) tensor count", keep, _nc, len(S))
            del _m
            CHK["regression_v8"]["keeps"][keep] = f"equal ({_nc} tensors)"
        if keep == "none":
            for n in PRE:   # (b)
                assert torch.equal(torch.sort(S[n].reshape(-1)).values, torch.sort(PRE[n].reshape(-1)).values), n
            NONE = S
            CHK["keeps"][keep] = dict(n_shuffled=n_s, n_kept=n_k, n_changed=sum(not torch.equal(S[n], PRE[n]) for n in PRE))
        else:
            kept = [n for n in PRE if in_keep(G[n], keep, NL)]
            for n in PRE:   # (c)
                assert torch.equal(S[n], PRE[n] if n in kept else NONE[n]), (keep, n)
            CHK["keeps"][keep] = dict(n_shuffled=n_s, n_kept=n_k, frac_params_kept=sum(PRE[n].numel() for n in kept) / NPAR,
                                      kept_example=kept[:3])
        log(f"init check {keep}: {CHK['keeps'][keep]}")
    _d1 = {n for n in PRE if in_keep(G[n], "deltanet_first_half", NL)}   # v9 (e)
    _d2 = {n for n in PRE if in_keep(G[n], "deltanet_second_half", NL)}
    _dn = {n for n in PRE if G[n][0] == "deltanet"}
    assert not (_d1 & _d2) and (_d1 | _d2) == _dn and len(_d1) == len(_d2) == 90, ("(e)", len(_d1), len(_d2), len(_dn))
    CHK["v9_split"] = dict(deltanet=len(_dn), deltanet_first_half=len(_d1), deltanet_second_half=len(_d2),
                           layers_first=sorted({G[n][1] for n in _d1}), layers_second=sorted({G[n][1] for n in _d2}))
    log(f"init check (e): {CHK['v9_split']}; (f): {CHK['regression_v8']}")
    CHK["groups"] = {g: len(v) for g, v in CHK["groups"].items()}
    json.dump(CHK, open(a.init_check, "w"), indent=1)
    log(f"init check passed -> {a.init_check}")
    sys.exit(0)

# ---------------------------------------------------------------- data (authors' functions)
main.setup_seed(a.seed)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
assert (rx_train, rx_test) == dfe.fold_split(a.round)
x_tr, x_va, y_tr, y_va = main.prepare_dataset(a.dataset, rx_train, [1, 2], TX, "non_equalized", True, a.seed)
log(f"train rx {rx_train}\n  test rx {rx_test}\n  train {x_tr.shape} val {x_va.shape}")
DL = torch.utils.data.DataLoader
TD = torch.utils.data.TensorDataset
train_loader = DL(TD(torch.Tensor(x_tr), torch.Tensor(y_tr)), batch_size=a.bs, shuffle=True)
val_loader = DL(TD(torch.Tensor(x_va), torch.Tensor(y_va)), batch_size=a.eval_bs, shuffle=False)

model = QwenRFF(a.qwen, a.init, dr=a.dropout, lora=a.lora, lora_alpha=a.lora_alpha).cuda()
FRZ = {}
if a.freeze == "norms":   # v7: only normalisation weights stay trainable inside the decoder
    for _n, _q in model.lm.named_parameters():
        _q.requires_grad_("norm" in _n.lower())
    FRZ = dict(trainable_decoder=[_n for _n, _q in model.lm.named_parameters() if _q.requires_grad])
    log(f"freeze norms: {len(FRZ['trainable_decoder'])} decoder tensors trainable, e.g. {FRZ['trainable_decoder'][:4]}")
n_par = sum(p.numel() for p in model.parameters())
train_params = [p for p in model.parameters() if p.requires_grad]
n_train = sum(p.numel() for p in train_params)
log(f"model {model.cfg_name} H={model.H} emb_rms={model.emb_rms:.4f} params {n_par / 1e6:.1f} M, trainable "
    f"{n_train / 1e6:.2f} M, LoRA modules {model.n_lora}, layers {len(model.lm.layers)}, torch {torch.__version__}")
assert a.init == "pretrained" or not a.lora, "random init + LoRA is not a meaningful arm"

wpath = os.path.join(a.workdir, "weights", f"qwen_{TAG}.pt")


def run_eval(loader):
    model.eval()
    tot, cor, n = 0.0, 0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for xb, yb in loader:
            xb, yb = xb.cuda(non_blocking=True), yb.long().cuda(non_blocking=True)
            out = F.log_softmax(model(xb)[1].float(), 1)
            tot += F.nll_loss(out, yb, reduction="sum").item()
            cor += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    return tot / n, 100.0 * cor / n


SA = {"seen": 0, "shifted": 0, "calls": 0}
SA_RNG = np.random.RandomState(a.seed + 7)


def shift_batch(xb):
    """v3: xb (B, 2, 256) CPU tensor -> randomly shifted, re-normalised copy"""
    x = xb.numpy().copy()
    n = x.shape[-1]
    pick = np.nonzero(SA_RNG.rand(len(x)) < a.shift_aug)[0]
    for i in pick:
        s_ = int(SA_RNG.randint(a.shift_min, a.shift_max + 1)) * (1 if SA_RNG.rand() < 0.5 else -1)
        y_ = np.zeros_like(x[i])
        if s_ > 0:
            y_[:, s_:] = x[i, :, :n - s_]
        else:
            y_[:, :n + s_] = x[i, :, -s_:]
        x[i] = y_ / np.sqrt((y_.astype(np.float64) ** 2).sum() / n)
    SA["seen"] += len(x)
    SA["shifted"] += len(pick)
    SA["calls"] += 1
    if SA["calls"] <= 3:
        log(f"  shift_aug check: {len(pick)}/{len(x)} shifted; mean power after {float((x ** 2).sum((1, 2)).mean() / n):.4f}")
    return torch.from_numpy(x)


# ---------------------------------------------------------------- v7: LP-FT phase 1 (decoder frozen)
LP = dict(history=[], best_epoch=0, best_val_loss=None)
if a.lpft:
    model.lm.requires_grad_(False)
    lp_params = [q for q in model.parameters() if q.requires_grad]
    lp_opt = torch.optim.Adam(lp_params, lr=a.lp_lr, weight_decay=0.0)
    log(f"LP-FT phase 1: decoder frozen, {sum(q.numel() for q in lp_params) / 1e6:.3f} M trainable, lr {a.lp_lr}")
    lp_best, lp_bad, lp_step, lp_state = float("inf"), 0, 0, None
    for ep in range(1, a.lp_epochs + 1):
        model.train()
        te = time.time()
        tl, tc, tn = 0.0, 0, 0
        for xb, yb in train_loader:
            if a.shift_aug:
                xb = shift_batch(xb)
            xb, yb = xb.cuda(non_blocking=True), yb.long().cuda(non_blocking=True)
            if lp_step < a.warmup:
                for g in lp_opt.param_groups:
                    g["lr"] = a.lp_lr * (lp_step + 1) / a.warmup
            lp_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logit = model(xb)
            out = F.log_softmax(logit.float(), 1)
            loss = F.nll_loss(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lp_params, a.clip)
            lp_opt.step()
            lp_step += 1
            tl += loss.item() * len(yb)
            tc += (out.argmax(1) == yb).sum().item()
            tn += len(yb)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"non-finite loss at LP step {lp_step}")
            if a.max_steps and lp_step >= a.max_steps:
                break
        vl, va = run_eval(val_loader)
        LP["history"].append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va,
                                  sec=time.time() - te))
        msg = f"LP ep {ep} train {tl / tn:.4f} / {100 * tc / tn:.2f}%  val {vl:.4f} / {va:.2f}%  {time.time() - te:.0f}s"
        if vl < lp_best:
            lp_best, lp_bad = vl, 0
            lp_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                        if not k.startswith("lm.")}
            LP.update(best_epoch=ep, best_val_loss=vl)
            msg += "  * best"
        else:
            lp_bad += 1
        log(msg)
        if lp_bad >= a.lp_patience or (a.max_steps and lp_step >= a.max_steps):
            break
    model.load_state_dict(lp_state, strict=False)
    model.lm.requires_grad_(True)
    log(f"LP-FT phase 1 done: best epoch {LP['best_epoch']} (val loss {lp_best:.4f}); phase 2 = full fine-tuning")
    del lp_opt
train_params = [p for p in model.parameters() if p.requires_grad]
n_train = sum(p.numel() for p in train_params)
opt = torch.optim.Adam(train_params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)
log(f"phase-2 / main optimizer: {n_train / 1e6:.3f} M trainable, lr {a.lr}")

# ---------------------------------------------------------------- training (authors' rule, see docstring)
hist, best, bad, step, stop = [], float("inf"), 0, 0, False
best_state, best_ep = None, 0
for ep in range(1, a.epochs + 1):
    model.train()
    te = time.time()
    tl, tc, tn = 0.0, 0, 0
    for xb, yb in train_loader:
        if a.shift_aug:   # v3: random time shift of the training batch (CPU, before the copy to the GPU)
            xb = shift_batch(xb)
        xb, yb = xb.cuda(non_blocking=True), yb.long().cuda(non_blocking=True)
        if step < a.warmup:
            for g in opt.param_groups:
                g["lr"] = a.lr * (step + 1) / a.warmup
        opt.zero_grad(set_to_none=True)
        bl = 0.0
        for xs, ys in (zip(xb.split(a.micro), yb.split(a.micro)) if a.micro else [(xb, yb)]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logit = model(xs)
            out = F.log_softmax(logit.float(), 1)
            loss = F.nll_loss(out, ys, reduction="sum") / len(yb)   # = mean over the full batch of --bs
            loss.backward()
            bl += loss.item()
            tc += (out.argmax(1) == ys).sum().item()
        gn = torch.nn.utils.clip_grad_norm_(train_params, a.clip)
        opt.step()
        step += 1
        tl += bl * len(yb)
        tn += len(yb)
        if not math.isfinite(bl):
            raise RuntimeError(f"non-finite loss at step {step}")
        if a.max_steps and step >= a.max_steps:
            stop = True
            break
    vl, va = run_eval(val_loader)
    lr_now = opt.param_groups[0]["lr"]
    if step >= a.warmup:
        sched.step(vl)
    hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va, lr=lr_now,
                     sec=time.time() - te, grad_norm=float(gn), mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30))
    msg = (f"ep {ep} train {tl / tn:.4f} / {100 * tc / tn:.2f}%  val {vl:.4f} / {va:.2f}%  lr {lr_now:.2e}  "
           f"{time.time() - te:.0f}s  mem {hist[-1]['mem_gb']:.1f} GB")
    if vl < best:
        # 2026-11-15: keep the best state in CPU RAM and write it to disk once after training. Saving a 2 GB
        # checkpoint at every improving epoch put large write bursts on the server's USB disk, which went
        # offline on 11-14 right after such writes (uas write timeouts).
        best, bad, best_ep = vl, 0, ep
        trainable = {n for n, q in model.named_parameters() if q.requires_grad}
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                      if k in trainable or not a.lora}
        msg += "  * best"
    else:
        bad += 1
    log(msg)
    if stop or bad >= 10:
        log(f"stop at epoch {ep} ({'max_steps' if stop else 'early stopping'}), best val loss {best:.4f}")
        break

# ---------------------------------------------------------------- evaluation: same sets / probes as diag_fan_errors
assert best_state is not None, "validation loss never finite"
torch.save({"state": best_state, "args": vars(a), "epoch": best_ep}, wpath)   # written once per run
log(f"saved best (epoch {best_ep}) to {wpath}")
missing, unexpected = model.load_state_dict(best_state, strict=not a.lora)
assert not unexpected and all(not q.requires_grad for n, q in model.named_parameters() if n in set(missing))
model.eval()


def predict_probs(x):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(x), a.eval_bs):
            _, o = model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).cuda())
            out.append(torch.softmax(o.float(), 1).cpu().numpy())
    return np.concatenate(out)


U = {(r, d): load_single_dataset(a.dataset, r, d, TX, "non_equalized") for r in range(RX) for d in (1, 2, 3, 4)}
tr_units = [(r, d) for r in rx_train for d in (1, 2)]
uid_all = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in tr_units])
_, vidx = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=a.seed)
xt = np.concatenate([U[u][0] for u in tr_units])
yt = np.concatenate([U[u][1] for u in tr_units])
assert np.array_equal(yt[vidx], y_va) and np.allclose(xt[vidx], x_va), "val split differs from main.prepare_dataset"
sets = {"seen_same": (xt[vidx], yt[vidx], uid_all[vidx])}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    sets[c] = (np.concatenate([U[u][0] for u in us]), np.concatenate([U[u][1] for u in us]),
               np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us]))
entry = {"cond": {}, "probes": {}, "n_val": int(len(vidx))}
P, Y, UI, CI = [], [], [], []
for ci, c in enumerate(dfe.CONDS):
    x, y, uid = sets[c]
    pr = predict_probs(x)
    pred = pr.argmax(1)
    entry["cond"][c] = dict(overall=dfe.by_model(pred == y, uid), units=dfe.unit_table(pred, y, uid))
    P.append(pr.astype(np.float16)), Y.append(y.astype(np.int8)), UI.append(uid.astype(np.int16))
    CI.append(np.full(len(y), ci, np.int8))
np.savez_compressed(os.path.join(a.workdir, f"probs_{TAG}.npz"), probs=np.concatenate(P), label=np.concatenate(Y),
                    unit=np.concatenate(UI), cond=np.concatenate(CI), cond_names=np.array(dfe.CONDS))
log("eval " + " ".join(f"{c} {entry['cond'][c]['overall']['all']:.2f}" for c in dfe.CONDS))
if not a.no_probes:
    for s in ("CR", "seen_same"):
        x, y, uid = sets[s]
        z = dfe.to_c(x)
        entry["probes"][s] = {}
        for name, fn, renorm in dfe.probe_list():
            rng = np.random.RandomState(12345)
            xp = dfe.to_r(fn(z, rng))
            if renorm:
                xp = preprocessing(xp.copy())
            entry["probes"][s][name] = dfe.by_model(predict_probs(xp).argmax(1) == y, uid)
    log("probes CR " + " ".join(f"{n} {v['all']:.1f}" for n, v in entry["probes"]["CR"].items()
                                 if n.startswith(("clean", "noise"))))
json.dump({"args": vars(a), "model": dict(cls=model.cfg_name, H=model.H, emb_rms=model.emb_rms, params=n_par,
                                          trainable=n_train, n_lora=model.n_lora),
           "history": hist, "res": {f"r{a.round}_s{a.seed}": entry},
           "shift_aug": dict(SA, p=a.shift_aug, smin=a.shift_min, smax=a.shift_max),
           "v7": dict(freeze=a.freeze, lpft=a.lpft, lp=LP, frz=FRZ),
           "v8": dict(init=a.init, keep_pretrained=a.keep_pretrained, n_shuffled=model.n_shuffled, n_kept=model.n_kept)},
          open(os.path.join(a.workdir, f"qwen_{TAG}.json"), "w"), indent=1)
log("DONE")
