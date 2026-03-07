from typing import List
import torch 
import torch.nn as nn
from torch.nn import functional as F

## Import dataset 
with open(
    file='input.txt',
    mode='r',
    encoding='utf-8'
) as f: 
    text = f.read()

## Hyperparameters
torch.manual_seed(42)
batch_size = 32 # dimension D of the input
block_size = 8 # context length N of the input
learning_rate = 1e-3
max_iter = 10000
eval_interval = 300 
eval_iters = 200
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
n_embd = 32
head_size = 16
dropout = 0.5
print(device)
print(torch.__version__)
print(torch.backends.mps.is_available())
print(torch.backends.mps.is_built())


## Unique chars in input text
chars = sorted(list(set(text)))
vocab_size = len(chars)

## Create a mapping from chars to ints
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}

def encode(s: str):
    return [stoi[c] for c in s]

def decode(ls: List[int]):  
    return ''.join([itos[i] for i in ls])

# print(decode(encode("Hi there")))

## Create tensor
data = torch.tensor(encode(text), dtype=torch.long)

## Train/val/test split
n1 = int(0.9*len(data))
n2 = int(0.95*len(data))
train = data[:n1]
val = data[n1:n2]
test = data[n2:]

def get_batch(split: str):
    data = train if split=='train' else val
    ix = torch.randint(len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]) # batch_size x block_size = D x N
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) 
    return x,y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class BigramLanguageModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            Block(n_embd, n_head=4),
            Block(n_embd, n_head=4),
            Block(n_embd, n_head=4),
            nn.LayerNorm(n_embd),
        )
        self.lm_head = nn.Linear(n_embd, vocab_size)
        

    
    def forward(self, idx, target=None):
        # idx and target are both DxN
        D, N = idx.shape
        token_emb = self.token_embedding_table(idx) # DxNxChannel where Channel = vocab_size
        pos_emb = self.position_embedding_table(torch.arange(N, device=device)) # NxC
        x = token_emb + pos_emb
        x = self.blocks(x)
        logits = self.lm_head(x)
        if target is None: 
            loss = None
        else:
            D, N, C = logits.shape
            logits = logits.view(D*N, C)
            target = target.view(D*N)
            loss = F.cross_entropy(input=logits, target=target)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        # idx is DxN
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond) # DxNxC
            logits = logits[:, -1, :]  # DxC
            probs = F.softmax(logits,dim=1) # DxC
            # sample from distribution
            idx_next = torch.multinomial(input=probs, num_samples=1) # Dx1
            idx = torch.cat((idx, idx_next),dim=1) # Dx(N+1)
        return idx


class Head(nn.Module):
    """One scaled dot produc self-attention head"""
    def __init__(self, head_size, **kwargs):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
    
    def forward(self, x: torch.tensor):
        D, N, C = x.shape
        k = self.key(x)     # DxNxC
        q = self.query(x)   # DxNxC
        # compute affinities
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5) # DxNxC @ DxCxN = DxNxN
        wei = wei.masked_fill(self.tril[:N, :N]==0, float('-inf')) # DxNxN
        wei = F.softmax(wei, dim=-1)
        # weighted aggregation of the values
        v = self.value(x)
        out = wei @ v # DxNxN @ DxNxC = DxNxC
        return out


class MultiheadAttention(nn.Module):
    """Multiple scaled dot product self-attention heads."""
    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size=head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = torch.cat([h(x) for h in self.heads], dim=-1)
        x = self.dropout(self.proj(x))
        return x


class FeedForward(nn.Module):
    """Simple MLP"""
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: multihead self-attention (communication) and then MLP (computation)."""
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd//n_head
        self.sa = MultiheadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)


    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# xb, yb = get_batch('train')
model = BigramLanguageModel()
m = model.to(device)
# logits, loss = m(xb, yb)
# print(logits, loss)

# Random untrained benchmark
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(idx, max_new_tokens=eval_interval)[0].tolist()))


# Torch optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
for steps in range(max_iter):
    # sample a batch of the data
    xb, yb = get_batch('train')
    xb, yb = xb.to(device), yb.to(device)
    # evaluate the loss
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
print(loss.item())
# Simply trained model 
print(decode(m.generate(idx, max_new_tokens=eval_interval)[0].tolist()))

