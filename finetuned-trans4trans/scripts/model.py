import sys

import torch
from torch.nn import functional as F



def load_model(repo, checkpoint):
    sys.path.insert(0, str(repo))

    from segmentron.config import cfg
    cfg.update_from_file(str(repo / "configs/trans10kv2/pvt_tiny_FPT.yaml"))
    cfg.PHASE = "test"
    cfg.TEST.TEST_MODEL_PATH = ""
    cfg.TEST.SCALES = [1.0]
    cfg.TEST.FLIP = False
    from segmentron.models.model_zoo import get_segmentation_model

    model = get_segmentation_model().eval()
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in weights:
        weights = weights["state_dict"]
    model.load_state_dict(weights)

    # Use PyTorch attention to save GPU memory.
    from segmentron.models.backbones.pvt import Attention

    Attention.forward = attention
    return model


def attention(self, x, H, W):
    batch, tokens, channels = x.shape
    heads = self.num_heads
    head_dim = channels // heads

    q = self.q(x).reshape(batch, tokens, heads, head_dim)
    q = q.transpose(1, 2)

    # Only downsample the input for keys and values.
    if self.sr_ratio > 1:
        x = x.transpose(1, 2).reshape(batch, channels, H, W)
        x = self.sr(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

    kv = self.kv(x).reshape(batch, -1, 2, heads, head_dim)
    k, v = kv.permute(2, 0, 3, 1, 4)

    dropout = self.attn_drop.p if self.training else 0.0
    out = F.scaled_dot_product_attention(
        q, k, v, scale=self.scale, dropout_p=dropout
    )

    # Put the heads back together.
    out = out.transpose(1, 2).reshape(batch, tokens, channels)
    out = self.proj(out)
    return self.proj_drop(out)
