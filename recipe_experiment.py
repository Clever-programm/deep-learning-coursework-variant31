import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "recipe_outputs"
OUTPUT = OUTPUT_ROOT / "ru"


@dataclass(frozen=True)
class Corpus:
    name: str
    url: str
    revision: str
    download_path: str
    local_name: str
    license: str
    language: str
    text_field: str
    prompts: tuple[str, ...]

    @property
    def download_url(self):
        if self.language == "ru":
            return f"{self.url}/resolve/{self.revision}/{self.download_path}"
        return f"https://raw.githubusercontent.com/josephrmartinez/recipe-dataset/{self.revision}/{self.download_path}"


CORPORA = {
    "ru": Corpus("Поварёнок, d0rj/povarenok_recipes_detail",
                 "https://huggingface.co/datasets/d0rj/povarenok_recipes_detail",
                 "86f48150a1abe0387cc0af1502a538a64e5c446a", "data/train-00000-of-00002-d1fbf0221320b7a4.parquet",
                 "povarenok-00000.parquet", "Apache-2.0", "ru", "cooking_steps",
                 ("Разогреть духовку до", "На сковороде разогреть", "В миске смешать")),
    "en": Corpus("Epicurious recipes, josephrmartinez/recipe-dataset",
                 "https://github.com/josephrmartinez/recipe-dataset",
                 "c5a1e8dab69d46841d914be1f20cca6fbe4b6260", "13k-recipes.csv",
                 "13k-recipes.csv", "CC BY-SA 3.0", "en", "Instructions",
                 ("Preheat oven to", "Heat oil in a large skillet", "In a large bowl, combine")),
}

DEVICE = torch.device("cuda:0")
SEED = 31
PAD, UNK, BOS, EOS = range(4)
SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
WORDS = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|\d+(?:[./]\d+)*|[^\w\s]", re.UNICODE)
GRID = {
    "embedding_dim": (64, 128),
    "hidden_dim": (128, 256),
    "layers": (1, 2),
    "learning_rate": (0.001, 0.0003),
    "dropout": (0.2, 0.4),
    "batch_size": (32, 64),
    "seq_len": (20, 40),
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def word_tokenize(text):
    return WORDS.findall(normalize(text))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_instructions(path, corpus):
    if corpus.language == "ru":
        from pyarrow.parquet import ParquetFile

        for batch in ParquetFile(path).iter_batches(batch_size=1024, columns=[corpus.text_field]):
            for steps in batch.column(0).to_pylist():
                yield "\n".join(step for step in (steps or []) if step)
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                yield row[corpus.text_field] or ""


def split_recipes(path, corpus, maximum, seed):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        urllib.request.urlretrieve(corpus.download_url, temporary)
        temporary.replace(path)
    records = []
    seen = set()
    missing = duplicates = total = 0
    for index, text in enumerate(read_instructions(path, corpus)):
        total += 1
        key = normalize(text)
        if not key:
            missing += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        records.append((index, text.strip()))
    random.Random(seed).shuffle(records)
    n = min(maximum, len(records))
    if n < 10:
        raise ValueError("The dataset must supply at least ten unique nonempty recipes.")
    train_end, validation_end = int(n * 0.8), int(n * 0.9)
    splits = {
        "train": records[:train_end],
        "validation": records[train_end:validation_end],
        "test": records[validation_end:n],
    }
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "name": corpus.name,
        "url": corpus.url,
        "download_url": corpus.download_url,
        "source_file": corpus.download_path,
        "license_as_listed_by_mirror": corpus.license,
        "language": corpus.language,
        "text_field": corpus.text_field,
        "sha256": digest,
        "raw_rows": total,
        "empty_rows_removed": missing,
        "duplicate_rows_removed": duplicates,
        "unique_after_dedup": len(records),
        "sampled_recipes": n,
        "split": {name: len(rows) for name, rows in splits.items()},
        "split_before_tokenization": True,
    }
    return splits, metadata


def build_vocabulary(train_texts, vocab_limit):
    frequencies = Counter(token for text in train_texts for token in text)
    return [*SPECIAL_TOKENS, *(word for word, _ in frequencies.most_common(vocab_limit - len(SPECIAL_TOKENS)))]


def pack_recipes(recipes, seq_len):
    chunks = []
    for recipe in recipes:
        for start in range(0, len(recipe) - 1, seq_len):
            chunk = recipe[start:start + seq_len + 1]
            chunks.append(chunk + [PAD] * (seq_len + 1 - len(chunk)))
    return torch.tensor(chunks, dtype=torch.long, device=DEVICE)


class WordLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens, state=None):
        output, state = self.lstm(self.embedding(tokens), state)
        return self.output(self.dropout(output)), state


def run_epoch(model, data, batch_size, optimizer=None):
    training = optimizer is not None
    model.train(training)
    batches = data[torch.randperm(len(data), device=DEVICE)] if training else data
    total_loss = torch.zeros((), dtype=torch.float64, device=DEVICE)
    total_tokens = torch.zeros((), dtype=torch.long, device=DEVICE)
    with torch.set_grad_enabled(training):
        for block in batches.split(batch_size):
            inputs, targets = block[:, :-1].contiguous(), block[:, 1:].contiguous()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(inputs)
                loss_sum = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                                                       ignore_index=PAD, reduction="sum")
            tokens = (targets != PAD).sum()
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss_sum / tokens).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss_sum.detach()
            total_tokens += tokens
    n_tokens = total_tokens.item()
    loss = total_loss.item() / n_tokens
    if not math.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss {loss}")
    return {"loss": loss, "perplexity": math.exp(loss), "tokens": n_tokens}


def make_model(params, vocab_size):
    architecture = (params[key] for key in ("embedding_dim", "hidden_dim", "layers", "dropout"))
    model = WordLSTM(vocab_size, *architecture).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], fused=True)
    return model, optimizer


@torch.inference_mode()
def generate_recipe(model, prompt, vocabulary, seq_len, *, seed=SEED, temperature=0.8, top_k=20, max_new_tokens=60):
    model.eval()
    token_ids = {token: index for index, token in enumerate(vocabulary)}
    prompt_tokens = word_tokenize(prompt)
    ids = [BOS, *(token_ids.get(token, UNK) for token in prompt_tokens)]
    device = model.embedding.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    sampled = []
    for _ in range(max_new_tokens):
        context = torch.tensor([ids[-seq_len:]], device=device)
        logits, _ = model(context)
        scores = logits[0, -1] / temperature
        scores[[PAD, UNK, BOS]] = -torch.inf
        values, indices = scores.topk(min(top_k, len(vocabulary) - 3))
        next_id = indices[torch.multinomial(values.softmax(0), 1, generator=rng)].item()
        if next_id == EOS:
            break
        ids.append(next_id)
        sampled.append(vocabulary[next_id])
    text = " ".join([*prompt_tokens, *sampled])
    return re.sub(r"\s+([.,!?;:%°)])", r"\1", text)


def load_checkpoint(path=OUTPUT / "wordlstm.pt", device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    vocabulary = checkpoint["vocabulary"]
    architecture = (config[key] for key in ("embedding_dim", "hidden_dim", "layers", "dropout"))
    model = WordLSTM(len(vocabulary), *architecture)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), vocabulary, config


def load_results(path=OUTPUT / "results.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_figures(output, history, grid_results, best_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["train_loss"] for row in history], "o-", label="Train")
    ax.plot(epochs, [row["validation_loss"] for row in history], "o-", label="Validation")
    ax.axvline(best_epoch, linestyle="--", color="0.55", label="Selected checkpoint")
    ax.set(xlabel="Epoch", ylabel="Token cross-entropy", xticks=epochs)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "loss_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["validation_perplexity"] for row in history], "o-")
    ax.axvline(best_epoch, linestyle="--", color="0.55")
    ax.set(xlabel="Epoch", ylabel="Validation perplexity", xticks=epochs)
    fig.tight_layout()
    fig.savefig(output / "perplexity_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(grid_results) + 1), [row["validation_perplexity"] for row in grid_results])
    ax.scatter([1], [grid_results[0]["validation_perplexity"]], color="tab:orange", zorder=3)
    ax.set(xlabel="Configuration rank", ylabel="Grid validation perplexity")
    fig.tight_layout()
    fig.savefig(output / "grid_perplexity.png", dpi=180)
    plt.close(fig)


def experiment(data_path=None, output=None, *, language="ru", max_recipes=4500, max_vocab=4096,
               grid_train_recipes=192, grid_validation_recipes=96, final_epochs=10, memory_fraction=0.12, seed=SEED):
    if not torch.cuda.is_available() or "RTX 3090 Ti" not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError("Training requires a CUDA-enabled NVIDIA GeForce RTX 3090 Ti on cuda:0.")
    if min(grid_train_recipes, grid_validation_recipes, final_epochs) < 1 or max_vocab < 8:
        raise ValueError("Use positive training budgets and a vocabulary limit of at least eight.")
    torch.cuda.set_per_process_memory_fraction(memory_fraction, DEVICE)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats(DEVICE)
    corpus = CORPORA[language]
    output = Path(output) if output is not None else OUTPUT_ROOT / language
    data_path = Path(data_path) if data_path is not None else ROOT / "recipe_data" / corpus.local_name
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    splits, metadata = split_recipes(data_path, corpus, max_recipes, seed)
    write_json(output / "split_indices.json", {name: [index for index, _ in rows] for name, rows in splits.items()})
    tokens = {name: [word_tokenize(text) for _, text in rows] for name, rows in splits.items()}
    vocabulary = build_vocabulary(tokens["train"], max_vocab)
    token_ids = {token: index for index, token in enumerate(vocabulary)}
    encoded = {name: [[BOS, *(token_ids.get(word, UNK) for word in recipe), EOS] for recipe in rows]
               for name, rows in tokens.items()}
    metadata["unknown_token_rate"] = {name: sum(recipe.count(UNK) for recipe in rows) / sum(len(recipe) - 2 for recipe in rows)
                                      for name, rows in encoded.items()}
    grid_train = encoded["train"][:grid_train_recipes]
    grid_validation = encoded["validation"][:grid_validation_recipes]
    grid_data = {length: (pack_recipes(grid_train, length), pack_recipes(grid_validation, length))
                 for length in GRID["seq_len"]}
    print(f"{torch.cuda.get_device_name(DEVICE)} | {metadata['split']} | vocab={len(vocabulary)}", flush=True)
    grid_results = []
    for index, values in enumerate(itertools.product(*GRID.values()), start=1):
        params = dict(zip(GRID, values))
        torch.manual_seed(seed)
        model, optimizer = make_model(params, len(vocabulary))
        train_data, validation_data = grid_data[params["seq_len"]]
        train = run_epoch(model, train_data, params["batch_size"], optimizer)
        validation = run_epoch(model, validation_data, params["batch_size"])
        row = {"trial": index, **params, "train_loss": train["loss"], "train_tokens": train["tokens"],
               "validation_loss": validation["loss"], "validation_perplexity": validation["perplexity"],
               "validation_tokens": validation["tokens"], "optimizer_steps": math.ceil(len(train_data) / params["batch_size"])}
        grid_results.append(row)
        print(f"grid {index:03d}/128 | validation PPL {validation['perplexity']:.3f}", flush=True)
        del model, optimizer
    grid_elapsed = time.perf_counter() - started
    grid_results.sort(key=lambda row: (row["validation_perplexity"], row["trial"]))
    with (output / "grid_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grid_results[0]))
        writer.writeheader()
        writer.writerows(grid_results)
    best_params = {key: grid_results[0][key] for key in GRID}
    del grid_data, train_data, validation_data
    torch.manual_seed(seed)
    model, optimizer = make_model(best_params, len(vocabulary))
    train_data, validation_data = (pack_recipes(encoded[name], best_params["seq_len"]) for name in ("train", "validation"))
    history = []
    checkpoint = None
    best_loss = math.inf
    for epoch in range(1, final_epochs + 1):
        train = run_epoch(model, train_data, best_params["batch_size"], optimizer)
        validation = run_epoch(model, validation_data, best_params["batch_size"])
        row = {"epoch": epoch, **{f"train_{key}": value for key, value in train.items()},
               **{f"validation_{key}": value for key, value in validation.items()}}
        history.append(row)
        print(f"final {epoch:02d}/{final_epochs} | train loss {train['loss']:.4f} | validation PPL {validation['perplexity']:.3f}", flush=True)
        write_json(output / "history.json", history)
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            checkpoint = {"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                          "vocabulary": vocabulary, "config": best_params, "epoch": epoch}
            torch.save(checkpoint, output / "wordlstm.pt.tmp")
            (output / "wordlstm.pt.tmp").replace(output / "wordlstm.pt")
    model.load_state_dict(checkpoint["state_dict"])
    test_data = pack_recipes(encoded["test"], best_params["seq_len"])
    test = run_epoch(model, test_data, best_params["batch_size"])
    samples = [{"prompt": prompt, "seed": seed + i, "temperature": 0.8, "top_k": 20, "max_new_tokens": 60,
                "text": generate_recipe(model, prompt, vocabulary, best_params["seq_len"], seed=seed + i)}
               for i, prompt in enumerate(corpus.prompts)]
    result = {
        "dataset": metadata,
        "hardware": {"device": torch.cuda.get_device_name(DEVICE), "pytorch": str(torch.__version__),
                     "cuda": torch.version.cuda, "precision": "bfloat16 autocast", "allocator_memory_fraction": memory_fraction,
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(DEVICE), "peak_reserved_bytes": torch.cuda.max_memory_reserved(DEVICE)},
        "grid": {"search_space": GRID, "trials": len(grid_results), "epochs_per_trial": 1,
                 "train_recipes": len(grid_train), "validation_recipes": len(grid_validation),
                 "best_trial": grid_results[0], "elapsed_seconds": grid_elapsed},
        "model": {"architecture": "WordLSTM", "optimizer": "Adam", "gradient_clip_norm": 1.0, **best_params,
                  "vocab_size": len(vocabulary), "epochs": final_epochs, "best_epoch": checkpoint["epoch"], "seed": seed},
        "history": history,
        "test": test,
        "samples": samples,
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output / "generated_samples.json", samples)
    save_figures(output, history, grid_results, checkpoint["epoch"])
    write_json(output / "results.json", result)
    print(f"test loss {test['loss']:.4f} | test PPL {test['perplexity']:.3f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate WordLSTM on recipe instructions on RTX 3090 Ti.")
    parser.add_argument("--language", choices=CORPORA, default="ru")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-recipes", type=int, default=4500)
    parser.add_argument("--max-vocab", type=int, default=4096)
    parser.add_argument("--grid-train-recipes", type=int, default=192)
    parser.add_argument("--grid-validation-recipes", type=int, default=96)
    parser.add_argument("--final-epochs", type=int, default=10)
    parser.add_argument("--memory-fraction", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=SEED)
    options = vars(parser.parse_args())
    options["data_path"] = options.pop("data")
    experiment(**options)


if __name__ == "__main__":
    main()
