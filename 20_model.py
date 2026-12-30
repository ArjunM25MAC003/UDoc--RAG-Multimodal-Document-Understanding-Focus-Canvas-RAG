from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from torchvision.ops import roi_align
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model

def compute_spatial_features(boxes_6d, page_ids=None, bridge_adj=None):
    N, device, dtype = boxes_6d.size(0), boxes_6d.device, boxes_6d.dtype
    cx = 0.5 * (boxes_6d[:, 0] + boxes_6d[:, 2])
    cy = 0.5 * (boxes_6d[:, 1] + boxes_6d[:, 3])
    w, h = boxes_6d[:, 4].clamp(min=1e-4), boxes_6d[:, 5].clamp(min=1e-4)

    dx = cx[:, None] - cx[None, :]
    dy = cy[:, None] - cy[None, :]
    dw = torch.log(w[:, None] / w[None, :]).clamp(-5, 5)
    dh = torch.log(h[:, None] / h[None, :]).clamp(-5, 5)

    ix1, iy1 = torch.maximum(boxes_6d[:, 0:1], boxes_6d[:, 0]), torch.maximum(boxes_6d[:, 1:2], boxes_6d[:, 1])
    ix2, iy2 = torch.minimum(boxes_6d[:, 2:3], boxes_6d[:, 2]), torch.minimum(boxes_6d[:, 3:4], boxes_6d[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area = w * h
    iou = inter / (area[:, None] + area[None, :] - inter + 1e-6)

    same_page = torch.ones((N, N), device=device, dtype=dtype) if page_ids is None else (page_ids[:, None] == page_ids[None, :]).to(dtype)
    same_row = (torch.abs(dy) < 0.5 * (h[:, None] + h[None, :])).to(dtype) * same_page
    same_col = (torch.abs(dx) < 0.5 * (w[:, None] + w[None, :])).to(dtype) * same_page
    bridge = torch.zeros((N, N), device=device, dtype=dtype) if bridge_adj is None else bridge_adj.to(device=device, dtype=dtype) / 3.0

    return torch.stack([dx, dy, dw, dh, iou, same_row, same_col, same_page, bridge], dim=-1)


class SpatialGatedBlock(nn.Module):
    def __init__(self, d=256, heads=4, use_query_gate=True):
        super().__init__()
        self.heads, self.dh, self.use_q = heads, d // heads, use_query_gate
        self.q_v, self.k_s, self.v_s, self.o_v = [nn.Linear(d, d) for _ in range(4)]
        self.q_s, self.k_v, self.v_v, self.o_s = [nn.Linear(d, d) for _ in range(4)]
        self.n_v1, self.n_v2, self.n_s1, self.n_s2 = [nn.LayerNorm(d) for _ in range(4)]
        self.ff_v = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(d * 2, d))
        self.ff_s = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(d * 2, d))
        self.gate = nn.Sequential(nn.Linear(d * (3 if use_query_gate else 2), d // 2), nn.GELU(), nn.Linear(d // 2, 2))

    def _attn(self, q_in, kv_in, qp, kp, vp, op, bias):
        N, D = q_in.shape
        q = qp(q_in).view(N, self.heads, self.dh).transpose(0, 1)
        k = kp(kv_in).view(N, self.heads, self.dh).transpose(0, 1)
        v = vp(kv_in).view(N, self.heads, self.dh).transpose(0, 1)
        sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        if bias is not None: sc = sc + bias
        out = torch.matmul(F.softmax(sc, dim=-1), v).transpose(0, 1).contiguous().view(N, D)
        return op(out)

    def forward(self, hv, hs, bias=None, q_emb=None):
        hv = self.n_v2(self.n_v1(hv + self._attn(hv, hs, self.q_v, self.k_s, self.v_s, self.o_v, bias)) + self.ff_v(hv))
        hs = self.n_s2(self.n_s1(hs + self._attn(hs, hv, self.q_s, self.k_v, self.v_v, self.o_s, bias)) + self.ff_s(hs))
        g_in = torch.cat([hv, hs, q_emb.view(1, -1).expand(hv.size(0), -1)], dim=-1) if (self.use_q and q_emb is not None) else torch.cat([hv, hs], dim=-1)
        a = F.softmax(self.gate(g_in), dim=-1)
        av, as_ = a[:, 0:1], a[:, 1:2]
        return hv * (1.0 + av), hs * (1.0 + as_), av.squeeze(-1), as_.squeeze(-1)


class UDocPlus(nn.Module):
    def __init__(self, num_classes=4, d=256, layers=4, heads=4, text_model=CFG["text_model"],
                 use_spatial_bias=True, use_lora_vpool=True, use_query_gate=True):
        super().__init__()
        self.use_spatial_bias, self.use_lora_vpool, self.use_query_gate = use_spatial_bias, use_lora_vpool, use_query_gate
        self.vis_backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features[:6]
        self.vis_proj = nn.Linear(384, d)

        base_txt = AutoModel.from_pretrained(text_model)
        if use_lora_vpool:
            self.text_enc = get_peft_model(base_txt, LoraConfig(r=16, lora_alpha=32, target_modules=["query", "value"], lora_dropout=0.05))
        else:
            for p in base_txt.parameters(): p.requires_grad = False
            self.text_enc = base_txt

        self.text_proj = nn.Linear(base_txt.config.hidden_size, d)
        self.vpool_q, self.vpool_k = nn.Linear(d, d), nn.Linear(d, d)
        self.box_proj = nn.Linear(6, d)
        self.bias_mlp = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, heads))
        self.default_q = nn.Parameter(torch.randn(1, d) * 0.02)
        self.blocks = nn.ModuleList([SpatialGatedBlock(d, heads, use_query_gate) for _ in range(layers)])
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(d * 2, num_classes))
        self.rag_proj = nn.Linear(d * 2, d)

    def encode_query(self, ids, mask):
        return F.normalize(self.text_proj(self.text_enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]), dim=-1)

    def _visual_rois(self, images, boxes_px, page_chunk=8):
        N, P = boxes_px.size(0), images.size(0)
        v_all = torch.zeros((N, 384), device=images.device, dtype=torch.float32)
        with torch.autocast(device_type=images.device.type, enabled=False):
            for p0 in range(0, P, page_chunk):
                p1 = min(P, p0 + page_chunk)
                m = (boxes_px[:, 0] >= p0) & (boxes_px[:, 0] < p1)
                if not m.any(): continue
                fmap = self.vis_backbone(images[p0:p1].float())
                b = boxes_px[m].float().clone(); b[:, 0] -= float(p0)
                v_all[m] = roi_align(fmap, b, output_size=(3, 3), spatial_scale=1.0 / 16.0).mean((2, 3))
        return self.vis_proj(v_all.to(self.vis_proj.weight.dtype))

    def _text_feats(self, v_feat, ids, mask, chunk=64):
        outs = []
        for i in range(0, ids.size(0), chunk):
            j = min(ids.size(0), i + chunk)
            toks = self.text_proj(self.text_enc(input_ids=ids[i:j], attention_mask=mask[i:j]).last_hidden_state)
            if self.use_lora_vpool:
                sc = torch.bmm(self.vpool_q(v_feat[i:j]).unsqueeze(1), self.vpool_k(toks).transpose(1, 2)).squeeze(1) / math.sqrt(v_feat.size(-1))
                sc = sc.masked_fill(mask[i:j] == 0, -1e4)
                outs.append(torch.bmm(F.softmax(sc, dim=-1).unsqueeze(1), toks).squeeze(1))
            else:
                outs.append(toks[:, 0])
        return torch.cat(outs, dim=0)

    def forward(self, images, boxes_px, boxes_6d, ids, mask, page_ids=None, bridge_adj=None, query_emb=None):
        v = self._visual_rois(images, boxes_px)
        s = self._text_feats(v, ids, mask)
        pos = self.box_proj(boxes_6d.to(v.dtype))
        hv, hs = v + pos, s + pos
        bias = self.bias_mlp(compute_spatial_features(boxes_6d.to(v.dtype), page_ids, bridge_adj)).permute(2, 0, 1) if self.use_spatial_bias else None
        q = query_emb.to(v.dtype) if query_emb is not None else self.default_q.to(v.dtype)

        av, as_ = None, None
        for blk in self.blocks:
            hv, hs, av, as_ = blk(hv, hs, bias=bias, q_emb=q)
        hc = torch.cat([hv, hs], dim=-1)
        return {"logits": self.classifier(hc), "rag_embs": F.normalize(self.rag_proj(hc), dim=-1), "h_v": hv, "s_raw": s, "alpha_v": av, "alpha_s": as_}

    @torch.no_grad()
    def encode_long_doc(self, images, boxes_px, boxes_6d, ids, mask, page_ids, bridge_adj, query_emb=None, win=350):
        """Windowed inference so 50+ page PDFs never OOM on 16GB GPUs."""
        N = boxes_6d.size(0)
        if N <= win:
            return self.forward(images, boxes_px, boxes_6d, ids, mask, page_ids, bridge_adj, query_emb)
        v_all = self._visual_rois(images, boxes_px)
        s_all = self._text_feats(v_all, ids, mask)
        pos_all = self.box_proj(boxes_6d.to(v_all.dtype))
        q = query_emb.to(v_all.dtype) if query_emb is not None else self.default_q.to(v_all.dtype)
        embs, avs, ass = [], [], []
        for a in range(0, N, win):
            b = min(N, a + win)
            hv, hs = v_all[a:b] + pos_all[a:b], s_all[a:b] + pos_all[a:b]
            sub_b = bridge_adj[a:b, a:b] if bridge_adj is not None else None
            bias = self.bias_mlp(compute_spatial_features(boxes_6d[a:b].to(hv.dtype), page_ids[a:b], sub_b)).permute(2, 0, 1) if self.use_spatial_bias else None
            av, as_ = None, None
            for blk in self.blocks: hv, hs, av, as_ = blk(hv, hs, bias=bias, q_emb=q)
            embs.append(F.normalize(self.rag_proj(torch.cat([hv, hs], dim=-1)), dim=-1))
            avs.append(av); ass.append(as_)
        return {"rag_embs": torch.cat(embs), "alpha_v": torch.cat(avs), "alpha_s": torch.cat(ass)}


def udoc_plus_loss(out, labels, vla_w=0.4):
    """Cross-Entropy + UDoc Similarity-Preserving Vision-Language Alignment (VLA)."""
    ce = F.cross_entropy(out["logits"], labels)
    S, V = F.normalize(out["s_raw"], dim=-1), F.normalize(out["h_v"], dim=-1)
    vla = ((F.normalize(S @ S.T, dim=-1) - F.normalize(V @ V.T, dim=-1)) ** 2).mean()
    return ce + vla_w * vla

TEXT_TOK = AutoTokenizer.from_pretrained(CFG["text_model"])
print("UDocPlus model & tokenizer ready.")
