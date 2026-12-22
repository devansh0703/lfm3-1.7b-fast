"""Held-out perplexity of quantization variants vs bf16 gold."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, torch, torch.nn.functional as F, math
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors import safe_open
from awq_eval import sym_quant_, asym_quant_

from paths import model_snapshot
SNAP = model_snapshot()
VAL_TEXT = (
    "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions. It extends from the Arctic Ocean in the north to the Southern Ocean in the south and is bounded by the continents of Asia and Australia in the west and the Americas in the east. At 165,250,000 square kilometers in area, this largest division of the World Ocean covers about 46 percent of Earth's water surface and about 32 percent of its total surface area, making it larger than all of Earth's land area combined. The equator subdivides it into the North Pacific Ocean and South Pacific Ocean, with two exceptions: the Galapagos and Gilbert Islands are straddling it. The Mariana Trench in the western North Pacific is the deepest point in the world, reaching a depth of about 10,900 meters. "
    "In mathematics, a prime number is a natural number greater than 1 that is not a product of two smaller natural numbers. A natural number greater than 1 that is not prime is called a composite number. For example, 5 is prime because the only ways of writing it as a product, 1 times 5 or 5 times 1, involve 5 itself. However, 4 is composite because it is a product of two numbers that are both smaller than 4. Primes are central in number theory because of the fundamental theorem of arithmetic: every natural number greater than 1 is either a prime itself or can be factorized as a product of primes that is unique up to their order. "
    "A database is an organized collection of data maintained electronically in a computer system. Small databases can be stored on a file system, while large databases are hosted on computer clusters or cloud storage. The design of databases spans formal techniques and practical considerations, including data modeling, efficient data representation and storage, query languages, security and privacy of sensitive data, and distributed computing issues, including supporting concurrent access and fault tolerance. A database management system is the software that interacts with end users, applications, and the database itself to capture and analyze data. "
    "In music, harmony is the process by which the composition of individual sounds, or superpositions of sounds, is analyzed by hearing. Usually, this means simultaneously occurring frequencies, pitches, or chords. Harmony is a perceptual property of music, and along with melody and rhythm, it is one of the building blocks of music. Harmony is often said to refer to the vertical aspect of music, as distinguished from melodic line, or the horizontal aspect. The study of harmony involves chords and their construction and chord progressions and the principles of connection that govern them. "
    "The human brain is the central organ of the human nervous system, and with the spinal cord makes up the central nervous system. The brain consists of the cerebrum, the brainstem and the cerebellum. It controls most of the activities of the body, processing, integrating, and coordinating the information it receives from the sense organs, and making decisions as to the instructions sent to the rest of the body. The brain is contained in, and protected by, the skull bones of the head. The cerebrum is the largest part of the human brain, divided into two cerebral hemispheres. "
    "A compiler is computer software that translates computer code written in one programming language into another language. The name compiler is primarily used for programs that translate source code from a high-level programming language to a lower-level language to create an executable program. A compiler is likely to perform many or all of the following operations: preprocessing, lexical analysis, parsing, semantic analysis, conversion of input programs to an intermediate representation, code optimization, and code generation. Compilers are used for many different kinds of programming languages, from low-level assembly languages to high-level scripting languages. "
    "Climate change is a long-term change in the average weather patterns that have come to define Earth's local, regional and global climates. These changes have a broad range of observed effects that are synonymous with the term. Changes observed in Earth's climate since the early 20th century are primarily driven by human activities, particularly fossil fuel burning, which increases heat-trapping greenhouse gas levels in Earth's atmosphere, raising Earth's average surface temperature. Natural processes, such as changes in the Sun's energy output and Earth's volcanic activity, also contribute to climate change, but their influence is much smaller than that of human activities. "
)


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(SNAP)
    model = AutoModelForCausalLM.from_pretrained(SNAP, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    sf = safe_open(SNAP + "/model.safetensors", framework="pt", device="cpu")
    layer_types = model.config.layer_types
    ids = tok(VAL_TEXT, return_tensors="pt")["input_ids"][0][:1024].view(1, -1).to("cuda")
    print("val tokens:", ids.shape[1])

    def restore():
        for i, layer in enumerate(model.model.layers):
            p = f"model.layers.{i}"
            for nm in ["operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"]:
                getattr(layer, nm).weight.data.copy_(sf.get_tensor(f"{p}.{nm}.weight").to("cuda"))
            for nm in ["w1", "w2", "w3"]:
                getattr(layer.feed_forward, nm).weight.data.copy_(sf.get_tensor(f"{p}.feed_forward.{nm}.weight").to("cuda"))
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

    def chunk_q(w, fn, bits, group):
        step = 8192
        for s in range(0, w.shape[0], step):
            fn(w.data[s:s + step], bits, group)

    @torch.no_grad()
    def ppl():
        out = model(ids, use_cache=False).logits.float()
        logp = F.log_softmax(out[0, :-1], dim=-1)
        nll = -logp[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean()
        return float(nll.exp())

    def quant(fn, bits, group):
        for i, layer in enumerate(model.model.layers):
            mats = [layer.feed_forward.w1.weight, layer.feed_forward.w2.weight, layer.feed_forward.w3.weight]
            if layer_types[i] == "conv":
                mats += [layer.conv.in_proj.weight, layer.conv.out_proj.weight]
            else:
                mats += [layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight,
                         layer.self_attn.o_proj.weight, layer.self_attn.gate_proj.weight]
            for m in mats:
                chunk_q(m, fn, bits, group)
        chunk_q(model.model.embed_tokens.weight, fn, bits, group)

    print(f"gold bf16: ppl {ppl():.4f}", flush=True)
    configs = [
        ("sym4_g128", sym_quant_, 4, 128),
        ("sym4_g64", sym_quant_, 4, 64),
        ("sym4_g32", sym_quant_, 4, 32),
        ("asym4_g128", asym_quant_, 4, 128),
        ("asym4_g64", asym_quant_, 4, 64),
        ("asym4_g32", asym_quant_, 4, 32),
        ("asym3_g32", asym_quant_, 3, 32),
        ("asym3_g64", asym_quant_, 3, 64),
    ]
    for name, fn, bits, group in configs:
        restore()
        torch.cuda.empty_cache()
        quant(fn, bits, group)
        torch.cuda.empty_cache()
        print(f"{name:14s}: ppl {ppl():.4f}", flush=True)


if __name__ == "__main__":
    main()
