import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def entmax_bisect(z, alpha, n_iter=64):
    z_max = z.amax(dim=-1, keepdim=True)
    alpha_t = alpha if torch.is_tensor(alpha) else torch.tensor(alpha, dtype=z.dtype, device=z.device)
    tau_lo = z_max - 1.0 / (alpha_t - 1.0)
    tau_hi = z_max.clone()
    for _ in range(n_iter):
        tau = (tau_lo + tau_hi) * 0.5
        inner = (alpha_t - 1.0) * (z - tau)
        p = inner.clamp(min=0).pow(1.0 / (alpha_t - 1.0))
        s = p.sum(dim=-1, keepdim=True)
        go_up = s >= 1.0
        tau_lo = torch.where(go_up, tau, tau_lo)
        tau_hi = torch.where(go_up, tau_hi, tau)
    tau = (tau_lo + tau_hi) * 0.5
    inner = (alpha_t - 1.0) * (z - tau)
    p = inner.clamp(min=0).pow(1.0 / (alpha_t - 1.0))
    return p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)


def hoyer_sparseness(a):
    N = a.shape[-1]
    l1 = a.norm(p=1, dim=-1)
    l2 = a.norm(p=2, dim=-1)
    return (math.sqrt(N) - l1 / l2.clamp(min=1e-8)) / (math.sqrt(N) - 1)


class LowRankLinear(nn.Module):
    def __init__(self, in_features, out_features, rank, bias=True):
        super().__init__()
        self.U = nn.Parameter(torch.empty(out_features, rank))
        self.V = nn.Parameter(torch.empty(in_features, rank))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.U, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.V, a=math.sqrt(5))

    def forward(self, x):
        w = self.U @ self.V.t()
        return F.linear(x, w, self.bias)

    def rank_reg(self):
        return 0.5 * (self.U.pow(2).sum() + self.V.pow(2).sum())


class SparseAttention(nn.Module):
    def __init__(self, dim, num_heads, attn_rank, alpha_init=1.2):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = LowRankLinear(dim, dim, attn_rank, bias=False)
        self.k = LowRankLinear(dim, dim, attn_rank, bias=False)
        self.v = LowRankLinear(dim, dim, attn_rank, bias=False)
        self.out = LowRankLinear(dim, dim, attn_rank)

        logit_init = math.log(alpha_init - 1.0) - math.log(1.0 - (alpha_init - 1.0))
        self.alpha_logit = nn.Parameter(torch.full((num_heads,), logit_init))

    @property
    def alpha(self):
        return 1.0 + torch.sigmoid(self.alpha_logit)

    def forward(self, x):
        B, N, C = x.shape
        H, D = self.num_heads, self.head_dim

        def reshape(t):
            return t.view(B, N, H, D).permute(0, 2, 1, 3)

        q, k, v = reshape(self.q(x)), reshape(self.k(x)), reshape(self.v(x))
        attn_logits = (q @ k.transpose(-2, -1)) * self.scale

        alpha = self.alpha.view(1, H, 1, 1)
        attn = entmax_bisect(attn_logits, alpha)

        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, C)
        return self.out(out), attn

    def rank_reg(self):
        return sum(m.rank_reg() for m in [self.q, self.k, self.v, self.out])

    def sparsity_loss(self, attn):
        B, H, N, _ = attn.shape
        rows = attn.reshape(B * H * N, -1)
        return 1.0 - hoyer_sparseness(rows).mean()


class FeedForward(nn.Module):
    def __init__(self, dim, ff_rank, expansion=4):
        super().__init__()
        hidden = dim * expansion
        self.w1 = LowRankLinear(dim, hidden, ff_rank)
        self.w2 = LowRankLinear(hidden, dim, ff_rank)

    def forward(self, x):
        return self.w2(F.gelu(self.w1(x)))

    def rank_reg(self):
        return self.w1.rank_reg() + self.w2.rank_reg()


class EncoderBlock(nn.Module):
    def __init__(self, dim, num_heads, attn_rank, ff_rank):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SparseAttention(dim, num_heads, attn_rank)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, ff_rank)

    def forward(self, x):
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x, attn_weights

    def rank_reg(self):
        return self.attn.rank_reg() + self.ff.rank_reg()


class SARTLREncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, dim=384, depth=8,
                 num_heads=6, attn_rank=32, ff_rank=48):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size

        self.patch_embed = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.pos_drop = nn.Dropout(p=0.0)
        self.patch_size = patch_size

        self.blocks = nn.ModuleList([
            EncoderBlock(dim, num_heads, attn_rank, ff_rank)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.reshape(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C * p * p)
        return x

    def forward(self, x):
        x = self._patchify(x)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.pos_drop(x)
        all_attn = []
        for block in self.blocks:
            x, attn = block(x)
            all_attn.append(attn)
        x = self.norm(x)
        return x[:, 0], all_attn

    def rank_reg(self):
        return sum(b.rank_reg() for b in self.blocks)

    def sparsity_loss(self, all_attn):
        losses = []
        for i, (block, attn) in enumerate(zip(self.blocks, all_attn)):
            losses.append(block.attn.sparsity_loss(attn))
        return torch.stack(losses).mean()


class ScoreHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.mlp(x).squeeze(-1)


class SARTLRSiamese(nn.Module):
    ATTRIBUTES = ["safe", "lively", "beautiful", "wealthy", "depressing", "boring"]

    def __init__(self, img_size=224, patch_size=16, dim=384, depth=8,
                 num_heads=6, attn_rank=32, ff_rank=48,
                 lambda_s=0.05, lambda_r=1e-4):
        super().__init__()
        self.encoder = SARTLREncoder(img_size, patch_size, dim, depth,
                                     num_heads, attn_rank, ff_rank)
        self.heads = nn.ModuleDict({
            attr: ScoreHead(dim) for attr in self.ATTRIBUTES
        })
        self.lambda_s = lambda_s
        self.lambda_r = lambda_r

    def encode(self, x):
        return self.encoder(x)

    def score(self, feat, attribute):
        return self.heads[attribute](feat)

    def forward(self, img_a, img_b, attribute):
        feat_a, attn_a = self.encode(img_a)
        feat_b, attn_b = self.encode(img_b)
        s_a = self.score(feat_a, attribute)
        s_b = self.score(feat_b, attribute)
        return s_a, s_b, attn_a, attn_b

    def compute_loss(self, img_a, img_b, labels, attribute):
        s_a, s_b, attn_a, _ = self.forward(img_a, img_b, attribute)
        p_ab = torch.sigmoid(s_a - s_b)
        loss_bt = F.binary_cross_entropy(p_ab, labels.float())
        loss_s = self.encoder.sparsity_loss(attn_a)
        loss_r = self.encoder.rank_reg() / len(list(self.encoder.parameters()))
        loss = loss_bt + self.lambda_s * loss_s + self.lambda_r * loss_r
        return loss, loss_bt.detach(), loss_s.detach(), loss_r.detach()
