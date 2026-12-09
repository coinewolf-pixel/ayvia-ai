"""
Ayvia — обучение СВОЕЙ мини-модели с нуля (PyTorch).

ЧЕСТНО: это маленькая модель уровня эксперимента. Она нужна, чтобы ты
СВОИМИ ГЛАЗАМИ увидел, как модель учится (loss падает шаг за шагом), и
обучил её на СВОИХ текстах (конституция, законы, Википедия — любой .txt).
Она НЕ станет умным собеседником, как ChatGPT — для этого (см. README)
дообучается открытая модель. Но это настоящая, ТВОЯ, обучаемая модель.

Запуск:
    pip install torch
    python train.py --data data/constitution.txt --steps 3000
Смотреть, как учится: каждые 100 шагов печатается loss (он должен падать).
Сгенерировать текст обученной моделью:
    python train.py --data data/constitution.txt --sample "Հոդված 1"
"""
from __future__ import annotations
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

# --- маленькие гиперпараметры: учится даже на слабом ПК/CPU ---
BLOCK = 128        # сколько символов модель видит за раз (контекст)
N_EMB = 192
N_HEAD = 6
N_LAYER = 4
DROPOUT = 0.1
BATCH = 32
LR = 3e-4


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMB, head_size, bias=False)
        self.query = nn.Linear(N_EMB, head_size, bias=False)
        self.value = nn.Linear(N_EMB, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK, BLOCK)))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        att = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        return att @ self.value(x)


class MultiHead(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        self.proj = nn.Linear(N_EMB, N_EMB)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.drop(self.proj(out))


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = N_EMB // N_HEAD
        self.sa = MultiHead(N_HEAD, head_size)
        self.ff = nn.Sequential(
            nn.Linear(N_EMB, 4 * N_EMB), nn.ReLU(),
            nn.Linear(4 * N_EMB, N_EMB), nn.Dropout(DROPOUT),
        )
        self.ln1 = nn.LayerNorm(N_EMB)
        self.ln2 = nn.LayerNorm(N_EMB)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class AyviaMiniLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMB)
        self.pos = nn.Embedding(BLOCK, N_EMB)
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(N_LAYER)])
        self.ln = nn.LayerNorm(N_EMB)
        self.head = nn.Linear(N_EMB, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        x = self.ln(self.blocks(x))
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=0.8):
        for _ in range(max_new):
            logits, _ = self(idx[:, -BLOCK:])
            logits = logits[:, -1, :] / temperature
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="путь к .txt для обучения")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--ckpt", default="ayvia_mini.pt")
    p.add_argument("--sample", default=None, help="сгенерировать текст по затравке и выйти")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = Path(args.data).read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda l: "".join(itos[i] for i in l)

    model = AyviaMiniLM(len(chars)).to(device)

    if args.sample is not None:
        ck = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(ck["model"])
        model.eval()
        start = torch.tensor([encode(args.sample) or [0]], dtype=torch.long, device=device)
        print(decode(model.generate(start, 400)[0].tolist()))
        return

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    def get_batch(split):
        d = train_data if split == "train" else val_data
        ix = torch.randint(len(d) - BLOCK - 1, (BATCH,))
        x = torch.stack([d[i:i + BLOCK] for i in ix])
        y = torch.stack([d[i + 1:i + BLOCK + 1] for i in ix])
        return x.to(device), y.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    print(f"Устройство: {device}. Символов: {len(text)}. Словарь: {len(chars)}.")
    print("Учимся... loss должен падать — это и значит, что модель обучается:")
    for step in range(args.steps):
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                xv, yv = get_batch("val")
                _, vl = model(xv, yv)
            model.train()
            print(f"шаг {step:5d} | train {loss.item():.3f} | val {vl.item():.3f}")

    torch.save({"model": model.state_dict(), "stoi": stoi, "itos": itos}, args.ckpt)
    print(f"Готово. Твоя модель сохранена в {args.ckpt}")


if __name__ == "__main__":
    main()
