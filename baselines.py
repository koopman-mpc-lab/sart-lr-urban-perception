import math
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


class _SiameseHead(nn.Module):
    def __init__(self, backbone, feat_dim, hidden=256):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Tanh(),
        )

    def forward_one(self, x):
        feat = self.backbone(x)
        if isinstance(feat, (list, tuple)):
            feat = feat[0]
        if feat.dim() > 2:
            feat = feat.mean(dim=list(range(1, feat.dim() - 1)))
        return self.head(feat).squeeze(-1)

    def forward(self, img_a, img_b):
        return self.forward_one(img_a), self.forward_one(img_b)

    def compute_loss(self, img_a, img_b, labels, attribute=None):
        s_a, s_b = self.forward(img_a, img_b)
        p = torch.sigmoid(s_a - s_b)
        return F.binary_cross_entropy(p, labels.float())


class _AlexBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, 4, 2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, 1, 2), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2),
        )
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Sequential(
            nn.Dropout(), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(inplace=True),
            nn.Dropout(), nn.Linear(4096, 4096), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class RSSCNNSiamese(nn.Module):
    ATTRIBUTES = ["safe", "lively", "beautiful", "wealthy", "depressing", "boring"]

    def __init__(self):
        super().__init__()
        self.branch = _AlexBranch()
        self.heads = nn.ModuleDict({
            attr: nn.Sequential(
                nn.Linear(4096, 512), nn.ReLU(inplace=True),
                nn.Linear(512, 1), nn.Tanh()
            )
            for attr in self.ATTRIBUTES
        })

    def score(self, x, attribute):
        feat = self.branch(x)
        return self.heads[attribute](feat).squeeze(-1)

    def forward(self, img_a, img_b, attribute):
        return self.score(img_a, attribute), self.score(img_b, attribute)

    def compute_loss(self, img_a, img_b, labels, attribute):
        s_a, s_b = self.forward(img_a, img_b, attribute)
        p = torch.sigmoid(s_a - s_b)
        return F.binary_cross_entropy(p, labels.float())


class _LinformerAttention(nn.Module):
    def __init__(self, dim, num_heads, seq_len, proj_k=64):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.E = nn.Parameter(torch.randn(num_heads, seq_len, proj_k) * 0.02)
        self.F = nn.Parameter(torch.randn(num_heads, seq_len, proj_k) * 0.02)

    def forward(self, x):
        B, N, C = x.shape
        H, D = self.num_heads, self.head_dim
        qkv = self.qkv(x).reshape(B, N, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        k = torch.einsum('bhnk,hnj->bhjk', k, self.E[:, :N])
        v = torch.einsum('bhnk,hnj->bhjk', v, self.F[:, :N])
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(out)


class _PerformerAttention(nn.Module):
    def __init__(self, dim, num_heads, nb_features=256):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.register_buffer(
            'omega', torch.randn(num_heads, self.head_dim, nb_features) / math.sqrt(self.head_dim)
        )

    @staticmethod
    def _favor_plus(q, k, v, omega, scale):
        B, H, N, D = q.shape
        q_prime = scale * torch.exp(
            q @ omega - (q.pow(2).sum(-1, keepdim=True) / 2 + math.log(omega.shape[-1]))
        )
        k_prime = torch.exp(
            k @ omega - (k.pow(2).sum(-1, keepdim=True) / 2 + math.log(omega.shape[-1]))
        )
        kv = torch.einsum('bhnd,bhnf->bhdf', k_prime, v)
        num = torch.einsum('bhnd,bhdf->bhnf', q_prime, kv)
        den = torch.einsum('bhnd,bhnd->bhn', q_prime, k_prime.sum(2, keepdim=True).expand_as(q_prime))
        return num / den.unsqueeze(-1).clamp(min=1e-6)

    def forward(self, x):
        B, N, C = x.shape
        H, D = self.num_heads, self.head_dim
        qkv = self.qkv(x).reshape(B, N, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = self._favor_plus(q, k, v, self.omega, self.scale)
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj(out)


class _EfficientViTBlock(nn.Module):
    def __init__(self, dim, num_heads, seq_len, attn_type="linformer", proj_k=64):
        super().__init__()
        if attn_type == "linformer":
            self.attn = _LinformerAttention(dim, num_heads, seq_len, proj_k)
        else:
            self.attn = _PerformerAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * 4
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class _EfficientViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, dim=384, depth=8,
                 num_heads=6, attn_type="linformer"):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Linear(3 * patch_size * patch_size, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.patch_size = patch_size
        seq_len = num_patches + 1
        self.blocks = nn.ModuleList([
            _EfficientViTBlock(dim, num_heads, seq_len, attn_type)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.reshape(B, C, H // p, p, W // p, p)
        return x.permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C * p * p)

    def forward(self, x):
        x = self.patch_embed(self._patchify(x))
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


class _MultiAttrSiamese(nn.Module):
    ATTRIBUTES = ["safe", "lively", "beautiful", "wealthy", "depressing", "boring"]

    def __init__(self, backbone, feat_dim):
        super().__init__()
        self.backbone = backbone
        self.heads = nn.ModuleDict({
            attr: nn.Sequential(
                nn.Linear(feat_dim, feat_dim // 2), nn.GELU(),
                nn.Linear(feat_dim // 2, 1), nn.Tanh()
            )
            for attr in self.ATTRIBUTES
        })

    def score(self, x, attribute):
        feat = self.backbone(x)
        if feat.dim() > 2:
            feat = feat.mean(dim=list(range(1, feat.dim() - 1)))
        return self.heads[attribute](feat).squeeze(-1)

    def forward(self, img_a, img_b, attribute):
        return self.score(img_a, attribute), self.score(img_b, attribute)

    def compute_loss(self, img_a, img_b, labels, attribute):
        s_a, s_b = self.forward(img_a, img_b, attribute)
        p = torch.sigmoid(s_a - s_b)
        return F.binary_cross_entropy(p, labels.float())


def build_baseline(name):
    if name == "rss_cnn":
        return RSSCNNSiamese()

    if name == "linformer_vit":
        backbone = _EfficientViT(attn_type="linformer")
        return _MultiAttrSiamese(backbone, 384)

    if name == "performer_vit":
        backbone = _EfficientViT(attn_type="performer")
        return _MultiAttrSiamese(backbone, 384)

    if not HAS_TIMM:
        raise ImportError("timm is required for timm-based baselines: pip install timm")

    timm_map = {
        "resnet50":    ("resnet50", True),
        "vit_b16":     ("vit_base_patch16_224", True),
        "swin_t":      ("swin_tiny_patch4_window7_224", True),
        "deit_s":      ("deit_small_patch16_224", True),
        "mobilevit_s": ("mobilevit_s", True),
    }
    if name not in timm_map:
        raise ValueError(f"Unknown baseline: {name!r}. "
                         f"Valid names: {list(timm_map) + ['rss_cnn','linformer_vit','performer_vit']}")
    timm_name, pretrained = timm_map[name]
    backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0, global_pool="avg")
    feat_dim = backbone.num_features
    return _MultiAttrSiamese(backbone, feat_dim)


BASELINE_NAMES = [
    "resnet50", "rss_cnn", "vit_b16", "swin_t", "deit_s",
    "linformer_vit", "performer_vit", "mobilevit_s",
]
