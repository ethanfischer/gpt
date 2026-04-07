"""
Word-level GPT trained with PyTorch + CUDA.
Same architecture as Karpathy's pure-Python GPT, but word-level tokenizer
and GPU-accelerated training.
"""

import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"using device: {device}")

# --- Dataset ---
if not os.path.exists('input.txt'):
    raise FileNotFoundError("input.txt not found — place your data file in the same directory")
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# --- Word-level Tokenizer ---
all_words = sorted(set(word for doc in docs for word in doc.split('-')))
word_to_id = {w: i for i, w in enumerate(all_words)}
BOS = len(all_words)
vocab_size = len(all_words) + 1
print(f"vocab size: {vocab_size} ({len(all_words)} unique words + BOS)")

def tokenize(doc):
    return [BOS] + [word_to_id[w] for w in doc.split('-')] + [BOS]

# --- Hyperparameters ---
n_layer = 2
n_embd = 64
n_head = 4
head_dim = n_embd // n_head
block_size = 20  # max words per title (longest is 16)
learning_rate = 3e-4
num_steps = 5000

# --- Model ---
class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.scale

class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(n_embd, n_embd, bias=False)
        self.wk = nn.Linear(n_embd, n_embd, bias=False)
        self.wv = nn.Linear(n_embd, n_embd, bias=False)
        self.wo = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, n_head, head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, n_head, head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, n_head, head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / (head_dim ** 0.5)
        mask = torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()
        attn = attn.masked_fill(mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention()
        self.norm2 = RMSNorm(n_embd)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.norm = RMSNorm(n_embd)
        self.layers = nn.ModuleList([Block() for _ in range(n_layer)])
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        nn.init.normal_(self.wte.weight, std=0.08)
        nn.init.normal_(self.wpe.weight, std=0.08)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.wte(idx)
        pos_emb = self.wpe(torch.arange(T, device=device))
        x = self.norm(tok_emb + pos_emb)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)

model = GPT().to(device)
print(f"num params: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.85, 0.99))
scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=num_steps)

# --- Training ---
model.train()
for step in range(num_steps):
    doc = docs[step % len(docs)]
    tokens = tokenize(doc)
    n = min(block_size, len(tokens) - 1)
    input_ids = torch.tensor(tokens[:n], device=device).unsqueeze(0)
    target_ids = torch.tensor(tokens[1:n+1], device=device).unsqueeze(0)

    logits = model(input_ids)
    loss = F.cross_entropy(logits.view(-1, vocab_size), target_ids.view(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()

    if (step + 1) % 100 == 0 or step == 0:
        print(f"step {step+1:5d} / {num_steps} | loss {loss.item():.4f}")

# --- Inference ---
temperature = 0.7
print("\n--- inference (new, hallucinated titles) ---")
model.eval()
with torch.no_grad():
    for sample_idx in range(20):
        token_id = BOS
        sample = []
        input_ids = torch.tensor([[token_id]], device=device)
        for pos_id in range(block_size):
            logits = model(input_ids)
            logits = logits[0, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            token_id = torch.multinomial(probs, 1).item()
            if token_id == BOS:
                break
            sample.append(all_words[token_id])
            input_ids = torch.cat([input_ids, torch.tensor([[token_id]], device=device)], dim=1)
            if input_ids.shape[1] >= block_size:
                break
        print(f"sample {sample_idx+1:2d}: {'-'.join(sample)}")
