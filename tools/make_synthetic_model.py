"""Make a small llama-style GGUF model with RANDOM weights, for testing the harness only.

It produces garbage text, but llama-bench does not care: speed and memory
behaviour depend on tensor sizes, not on what the weights mean. Use it to check
that the runner works on a new machine before downloading a real model.

NEVER use this model for the numbers in the report.

Needs: pip install numpy gguf   (or llama.cpp's gguf-py)
Usage:
    python3 tools/make_synthetic_model.py VOCAB.gguf OUT.gguf [--embd 2048] [--layers 12]
VOCAB.gguf can be llama.cpp's models/ggml-vocab-llama-spm.gguf.
"""

import argparse

import numpy as np
import gguf


def copy_tokenizer(reader, writer):
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        vtype = field.types[0]
        value = field.contents()
        if vtype == gguf.GGUFValueType.ARRAY:
            writer.add_key_value(key, value, vtype, sub_type=field.types[-1])
        else:
            writer.add_key_value(key, value, vtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocab")
    ap.add_argument("out")
    ap.add_argument("--embd", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--ff", type=int, default=5632)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    reader = gguf.GGUFReader(args.vocab)
    n_vocab = len(reader.fields["tokenizer.ggml.tokens"].data)
    rng = np.random.default_rng(args.seed)
    head_dim = args.embd // args.heads

    w = gguf.GGUFWriter(args.out, "llama")
    w.add_name("memcliff-synthetic-test-model")
    w.add_block_count(args.layers)
    w.add_context_length(4096)
    w.add_embedding_length(args.embd)
    w.add_feed_forward_length(args.ff)
    w.add_head_count(args.heads)
    w.add_head_count_kv(args.kv_heads)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(head_dim)
    w.add_vocab_size(n_vocab)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    copy_tokenizer(reader, w)

    q8 = gguf.GGMLQuantizationType.Q8_0

    def add(name, shape, quant=True):
        # gguf-py shapes are numpy order: (rows, cols) = (out, in)
        data = (rng.standard_normal(shape, dtype=np.float32) * 0.02).astype(np.float32)
        if quant:
            w.add_tensor(name, gguf.quants.quantize(data, q8), raw_dtype=q8)
        else:
            w.add_tensor(name, data)

    kv_dim = args.kv_heads * head_dim
    add("token_embd.weight", (n_vocab, args.embd))
    add("output_norm.weight", (args.embd,), quant=False)
    add("output.weight", (n_vocab, args.embd))
    for i in range(args.layers):
        p = "blk.%d." % i
        add(p + "attn_norm.weight", (args.embd,), quant=False)
        add(p + "attn_q.weight", (args.embd, args.embd))
        add(p + "attn_k.weight", (kv_dim, args.embd))
        add(p + "attn_v.weight", (kv_dim, args.embd))
        add(p + "attn_output.weight", (args.embd, args.embd))
        add(p + "ffn_norm.weight", (args.embd,), quant=False)
        add(p + "ffn_gate.weight", (args.ff, args.embd))
        add(p + "ffn_up.weight", (args.ff, args.embd))
        add(p + "ffn_down.weight", (args.embd, args.ff))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
