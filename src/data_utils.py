"""
Data loading and 8,192-vocab BPE tokenizer training for WikiText-2.
Caches tokenizer and uint16 token arrays under data/ for fast, deterministic reuse.
"""
import os
import json
import numpy as np
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def prepare_wikitext2_bpe(vocab_size: int = 8192) -> dict:
    """Train (or load cached) 8,192-vocab BPE tokenizer on WikiText-2 and encode splits."""
    tok_path = os.path.join(DATA_DIR, f"bpe_{vocab_size}.json")
    meta_path = os.path.join(DATA_DIR, f"wikitext2_bpe_{vocab_size}_meta.json")
    npy_paths = {
        split: os.path.join(DATA_DIR, f"wikitext2_{split}_ids.npy")
        for split in ("train", "validation", "test")
    }

    if os.path.exists(tok_path) and os.path.exists(meta_path) and all(
        os.path.exists(p) for p in npy_paths.values()
    ):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    train_txt = os.path.join(DATA_DIR, "wikitext2_train.txt")
    if not os.path.exists(train_txt):
        print(f"[INFO] {train_txt} not found; downloading Salesforce/wikitext (wikitext-2-raw-v1)...")
        os.makedirs(DATA_DIR, exist_ok=True)
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        for split in ("train", "validation", "test"):
            p = os.path.join(DATA_DIR, f"wikitext2_{split}.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(ds[split]["text"]))

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<unk>", "<eos>", "<pad>"],
        show_progress=False,
    )
    tokenizer.train([train_txt], trainer)
    tokenizer.save(tok_path)

    meta = {"vocab_size": tokenizer.get_vocab_size(), "tokenizer_path": tok_path, "splits": {}}
    for split in ("train", "validation", "test"):
        txt_path = os.path.join(DATA_DIR, f"wikitext2_{split}.txt")
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()
        ids = tokenizer.encode(text).ids
        arr = np.asarray(ids, dtype=np.uint16)
        np.save(npy_paths[split], arr)
        meta["splits"][split] = {"path": npy_paths[split], "num_tokens": int(arr.size)}

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


class TokenStreamDataset:
    """Deterministic contiguous chunk sampler for autoregressive LM training/eval."""

    def __init__(self, npy_path: str, seq_len: int = 256):
        self.tokens = np.load(npy_path).astype(np.int64)
        self.seq_len = seq_len
        self.num_tokens = int(self.tokens.size)
        # Non-overlapping contiguous blocks for clean validation evaluation
        self.num_blocks = (self.num_tokens - 1) // seq_len

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device):
        max_start = self.num_tokens - self.seq_len - 1
        starts = rng.integers(0, max_start, size=batch_size)
        x = np.stack([self.tokens[s : s + self.seq_len] for s in starts], axis=0)
        y = np.stack([self.tokens[s + 1 : s + self.seq_len + 1] for s in starts], axis=0)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )

    def iter_eval_batches(self, batch_size: int, device: torch.device, max_blocks: int = None):
        n_blocks = self.num_blocks if max_blocks is None else min(self.num_blocks, max_blocks)
        for i in range(0, n_blocks, batch_size):
            end = min(i + batch_size, n_blocks)
            xs, ys = [], []
            for b in range(i, end):
                s = b * self.seq_len
                xs.append(self.tokens[s : s + self.seq_len])
                ys.append(self.tokens[s + 1 : s + self.seq_len + 1])
            yield (
                torch.from_numpy(np.stack(xs, axis=0)).to(device, non_blocking=True),
                torch.from_numpy(np.stack(ys, axis=0)).to(device, non_blocking=True),
            )


if __name__ == "__main__":
    info = prepare_wikitext2_bpe(8192)
    print(json.dumps(info, indent=2, ensure_ascii=False))
