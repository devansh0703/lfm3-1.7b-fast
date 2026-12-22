"""Test AWQ-style channel scaling (exact, folded into weights) + quant variants on LFM3."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, torch, torch.nn.functional as F, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors import safe_open

from paths import model_snapshot
SNAP = model_snapshot()
PROMPTS = [
    "The capital of France is",
    "Explain in one sentence why the sky is blue.",
    "Write a Python function that returns the sum of two numbers.",
    "Once upon a time,",
    "Question: What is 17 * 24?\nAnswer:",
]
CALIB = [
    "The history of France begins with the Iron Age and the Gauls, who inhabited the region that is now France. The Roman Empire conquered Gaul in the first century BC, and the region remained under Roman rule for centuries. After the fall of Rome, the Franks established a kingdom, and in the year 800 Charlemagne was crowned emperor. The medieval period saw the rise of powerful feudal lords, the Crusades, and the construction of many cathedrals. In 1789 the French Revolution transformed the country, leading to the declaration of the rights of man and the rise of Napoleon Bonaparte. The nineteenth century brought industrialization, and the twentieth century saw France play a major role in two world wars and in the creation of the European Union.",
    "Photosynthesis is the process by which green plants and some other organisms use sunlight to synthesize nutrients from carbon dioxide and water. In plants, photosynthesis generally involves the green pigment chlorophyll and generates oxygen as a byproduct. The process takes place in two stages: the light-dependent reactions, which occur in the thylakoid membranes of the chloroplasts, and the light-independent reactions, known as the Calvin cycle, which occur in the stroma. During the light reactions, water molecules are split, releasing oxygen, and energy from sunlight is stored in the molecules ATP and NADPH. The Calvin cycle then uses this energy to convert carbon dioxide into glucose.",
    "A programming language is a system of notation for writing computer programs. Most programming languages are text-based formal languages, but they may also be graphical. They are a kind of computer language. Programming languages are described in terms of their syntax and semantics, usually defined by a formal language. Languages usually provide features such as a type system, variables, and mechanisms for error handling. An interpreter or compiler is required to execute a program written in a programming language. Python is a high-level, general-purpose programming language that emphasizes code readability with the use of significant indentation. It supports multiple programming paradigms, including structured, object-oriented and functional programming.",
    "The solar system consists of the Sun and the objects that orbit it, including eight planets, dwarf planets, moons, asteroids, comets and meteoroids. The four inner planets, Mercury, Venus, Earth and Mars, are terrestrial planets composed mainly of rock and metal. The four outer planets, Jupiter, Saturn, Uranus and Neptune, are giant planets. Jupiter and Saturn are gas giants made mostly of hydrogen and helium, while Uranus and Neptune are ice giants. Earth is the only planet known to harbor life. The Sun contains more than 99 percent of the mass of the solar system, and its gravity holds the planets in orbit.",
    "To write a Python function that adds two numbers, define the function with the def keyword and return the sum of the parameters. For example, def add(a, b): return a + b. You can then call the function with any two numbers, such as add(3, 4), which returns 7. Functions can also accept optional arguments with default values, and they can return multiple values using tuples. Good function names describe what the function does, and docstrings explain the purpose and usage of the function to other programmers.",
]

syms = []

@torch.no_grad()
def sym_quant_(w, bits, group):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << (bits - 1)) - 1
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    q = torch.round(wf / scale).clamp_(-qmax - 1, qmax)
    w.copy_((q * scale).view(N, K).to(w.dtype))

@torch.no_grad()
def asym_quant_(w, bits, group):
    N, K = w.shape
    wf = w.float().view(N, K // group, group)
    qmax = (1 << bits) - 1
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    mid = (mx + mn) / 2
    rng = (mx - mn).clamp_min(1e-8)
    scale = rng / qmax
    lo = mid - rng / 2
    q = torch.round((wf - lo) / scale).clamp_(0, qmax)
    w.copy_((q * scale + lo).view(N, K).to(w.dtype))


def get_layers(model):
    return model.model.layers


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    sf = safe_open(SNAP + "/model.safetensors", framework="pt", device="cpu")

    inputs = [tok(p, return_tensors="pt")["input_ids"].to("cuda") for p in PROMPTS]
    with torch.no_grad():
        gold = [model(x, use_cache=False).logits[0, -1].float() for x in inputs]

    # ---- collect calibration activation channel stats
    stats = {}  # key -> [sum_abs]
    def make_hook(key):
        def hook(mod, inp):
            x = inp[0].detach().float().reshape(-1, mod.in_features if hasattr(mod, "in_features") else inp[0].shape[-1])
            s = x.abs().sum(dim=0)
            if key not in stats:
                stats[key] = s.cpu().double()
            else:
                stats[key] += s.cpu().double()
        return hook
    handles = []
    for i, layer in enumerate(get_layers(model)):
        lt = layer.self_attn if hasattr(layer, "self_attn") else None
        handles.append(layer.operator_norm.register_forward_pre_hook(make_hook((i, "op"))))
        handles.append(layer.ffn_norm.register_forward_pre_hook(make_hook((i, "ffn"))))
        handles.append(layer.feed_forward.w2.register_forward_pre_hook(make_hook((i, "w2"))))
        if lt is not None:
            handles.append(lt.o_proj.register_forward_pre_hook(make_hook((i, "o"))))
        else:
            handles.append(layer.conv.out_proj.register_forward_pre_hook(make_hook((i, "o"))))
    calib_text = " ".join(CALIB * 2)
    cids = tok(calib_text, return_tensors="pt")["input_ids"][0]
    ntok = cids.numel()
    for s in range(0, ntok, 1024):
        chunk = cids[s:s + 1024].view(1, -1).to("cuda")
        model(chunk, use_cache=False)
    for h in handles:
        h.remove()
    print("calibration tokens:", ntok)

    def smooth(k):
        m = stats[k] / ntok
        return m.clamp_min(1e-8)

    def awq_scale(k, alpha, per_head_dim=False):
        m = smooth(k)
        if per_head_dim:
            m = m.view(16, 128).mean(dim=0)
        m = m ** alpha
        s = torch.exp(torch.log(m).mean())
        return (m / s).float().to("cuda")

    layer_types = model.config.layer_types

    def restore():
        # reload original tensors from safetensors (bf16)
        for i, layer in enumerate(get_layers(model)):
            p = f"model.layers.{i}"
            for nm in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"]:
                getattr(layer, nm).weight.data.copy_(sf.get_tensor(f"{p}.{nm}.weight").to("cuda"))
            layer.feed_forward.w1.weight.data.copy_(sf.get_tensor(f"{p}.feed_forward.w1.weight").to("cuda"))
            layer.feed_forward.w2.weight.data.copy_(sf.get_tensor(f"{p}.feed_forward.w2.weight").to("cuda"))
            layer.feed_forward.w3.weight.data.copy_(sf.get_tensor(f"{p}.feed_forward.w3.weight").to("cuda"))
            if layer_types[i] == "conv":
                layer.conv.in_proj.weight.data.copy_(sf.get_tensor(f"{p}.conv.in_proj.weight").to("cuda"))
                layer.conv.out_proj.weight.data.copy_(sf.get_tensor(f"{p}.conv.out_proj.weight").to("cuda"))
            else:
                for nm in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]:
                    getattr(layer.self_attn, nm).weight.data.copy_(sf.get_tensor(f"{p}.self_attn.{nm}.weight").to("cuda"))
                for nm in ["q_norm", "k_norm"]:
                    getattr(layer.self_attn, nm).weight.data.copy_(sf.get_tensor(f"{p}.self_attn.{nm}.weight").to("cuda"))
        model.model.embed_tokens.weight.data.copy_(sf.get_tensor("model.embed_tokens.weight").to("cuda"))
        model.model.embedding_norm.weight.data.copy_(sf.get_tensor("model.embedding_norm.weight").to("cuda"))

    @torch.no_grad()
    def apply_awq(alpha):
        for i, layer in enumerate(get_layers(model)):
            s_op = awq_scale((i, "op"), alpha)
            s_ffn = awq_scale((i, "ffn"), alpha)
            s_w2 = awq_scale((i, "w2"), alpha)
            s_o = awq_scale((i, "o"), alpha, per_head_dim=(layer_types[i] != "conv"))
            layer.operator_norm.weight.data.mul_((1.0 / s_op).to(torch.bfloat16))
            layer.ffn_norm.weight.data.mul_((1.0 / s_ffn).to(torch.bfloat16))
            layer.feed_forward.w1.weight.data.mul_(s_ffn.view(1, -1).to(torch.bfloat16))
            layer.feed_forward.w3.weight.data.mul_(s_ffn.view(1, -1).to(torch.bfloat16))
            layer.feed_forward.w2.weight.data.mul_(s_w2.view(1, -1).to(torch.bfloat16))
            layer.feed_forward.w3.weight.data.mul_((1.0 / s_w2).view(-1, 1).to(torch.bfloat16))
            if layer_types[i] == "conv":
                layer.conv.in_proj.weight.data.mul_(s_op.view(1, -1).to(torch.bfloat16))
                # C rows of in_proj
                C = layer.conv.in_proj.weight.data[2048:4096]
                C.mul_((1.0 / s_o).view(-1, 1).to(torch.bfloat16))
                layer.conv.out_proj.weight.data.mul_(s_o.view(1, -1).to(torch.bfloat16))
            else:
                for nm in ["q_proj", "k_proj", "v_proj", "gate_proj"]:
                    getattr(layer.self_attn, nm).weight.data.mul_(s_op.view(1, -1).to(torch.bfloat16))
                # v_proj rows scaled by 1/s_o (per head dim)
                vw = layer.self_attn.v_proj.weight.data.view(4, 128, 2048)
                vw.mul_((1.0 / s_o).view(1, 128, 1).to(torch.bfloat16))
                ow = layer.self_attn.o_proj.weight.data.view(2048, 16, 128)
                ow.mul_(s_o.view(1, 1, 128).to(torch.bfloat16))

    @torch.no_grad()
    def chunk_quant(w, kind, bits, group):
        fn = sym_quant_ if kind == "sym" else asym_quant_
        N = w.shape[0]
        step = 8192
        for s in range(0, N, step):
            fn(w.data[s:s + step], bits, group)

    @torch.no_grad()
    def quantize_all(kind, bits, group, skip_embed=False):
        for i, layer in enumerate(get_layers(model)):
            mats = [layer.feed_forward.w1.weight, layer.feed_forward.w2.weight, layer.feed_forward.w3.weight]
            if layer_types[i] == "conv":
                mats += [layer.conv.in_proj.weight, layer.conv.out_proj.weight]
            else:
                mats += [layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight,
                         layer.self_attn.o_proj.weight, layer.self_attn.gate_proj.weight]
            for m in mats:
                chunk_quant(m, kind, bits, group)
        if not skip_embed:
            chunk_quant(model.model.embed_tokens.weight, kind, bits, group)

    @torch.no_grad()
    def evaluate(name):
        outs = [model(x, use_cache=False).logits[0, -1].float() for x in inputs]
        top1 = 0; kl = 0.0; mad = 0.0
        for g, o in zip(gold, outs):
            top1 += int(g.argmax() == o.argmax())
            p = F.softmax(g, -1); lp = F.log_softmax(o, -1); lq = F.log_softmax(g, -1)
            kl += float((p * (lq - lp)).sum())
            mad += float((g - o).abs().mean())
        x = inputs[0]; gen = []
        for _ in range(24):
            out = model(x, use_cache=False)
            nt = int(out.logits[0, -1].argmax())
            gen.append(nt)
            x = torch.cat([x, torch.tensor([[nt]], device="cuda")], dim=1)
        print(f"{name:28s} top1 {top1}/5 mabs {mad/5:.4f} KL {kl/5:.5f} gen0={tok.decode(gen)[:80]!r}", flush=True)

    def run(name, awq_alpha, kind, bits, group):
        restore()
        if awq_alpha is not None:
            apply_awq(awq_alpha)
        # exactness check once (for first awq config)
        if name == "awq0.5_sym4_g128":
            with torch.no_grad():
                o0 = model(inputs[0], use_cache=False).logits[0, -1].float()
                print("  [fold exactness] maxdiff vs gold:", float((o0 - gold[0]).abs().max()))
        torch.cuda.empty_cache()
        quantize_all(kind, bits, group)
        evaluate(name)
        torch.cuda.empty_cache()

    run("rtn_sym4_g128", None, "sym", 4, 128)
    run("awq0.5_sym4_g128", 0.5, "sym", 4, 128)
    run("awq0.75_sym4_g128", 0.75, "sym", 4, 128)
    run("awq0.5_sym4_g64", 0.5, "sym", 4, 64)
    run("awq0.5_asym4_g64", 0.5, "asym", 4, 64)
    run("awq0.5_asym4_g32", 0.5, "asym", 4, 32)
    run("awq0.5_asym4_g128", 0.5, "asym", 4, 128)

if __name__ == "__main__":
    main()
