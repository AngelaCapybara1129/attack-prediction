"""雙人互動 ST-GCN（攻擊類型分類用）。

與 DualChannelIntentNet 的差異，針對 RWF-2000 實驗中找到的瓶頸（見 docs/report）：
  1. 輸入特徵：模型內部由座標推得 位置(2) + 速度(2) + 骨骼向量(2) = 6 通道。
     手工特徵實驗中最重要的是手腕加速度、手腕速度、全身速度變化，原模型只給位置，必須自行學出速度。
  2. 兩人互動：不再對兩人特徵取平均，而是逐時間步以 [max, mean, |差|] 對稱組合（與人物順序無關），
     並加入逐幀的雙人關係特徵（骨盆距離、接近速度、手腕到對方軀幹的距離、各自手腕速度、是否在畫面中）。
  3. 較小的骨幹（預設寬度 32，約數十萬參數），配合約 2,000 個訓練樣本。
  4. 時序端用雙向 GRU，最後對時間做 mean + max 池化。

輸入與資料格式不變：skel (N, 3, T, 33, 2)（第 3 通道 z 不使用）、xseq (N, T, 9)。
輸出：{"action_logits": (N, num_action), "embedding": (N, D)}。
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from app.core.intent.skeleton import MEDIAPIPE_EDGES, NUM_JOINTS, build_spatial_adjacency

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24
NUM_REL = 8


def _parents(num_node: int = NUM_JOINTS, root: int = L_HIP):
    """以左髖為根，對 MediaPipe 骨架做 BFS，回傳每個關節的父節點（根節點指向自己）。"""
    adj = {i: [] for i in range(num_node)}
    for a, b in MEDIAPIPE_EDGES:
        adj[a].append(b)
        adj[b].append(a)
    parent = list(range(num_node))
    seen, queue = {root}, [root]
    while queue:
        u = queue.pop(0)
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                parent[v] = u
                queue.append(v)
    return parent


class _Unit(nn.Module):
    def __init__(self, cin, cout, a_shape, stride=1, dropout=0.0, residual=True, kernel_t=9):
        super().__init__()
        self.k = a_shape[0]
        self.gcn = nn.Conv2d(cin, cout * self.k, 1)
        pad = (kernel_t - 1) // 2
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (kernel_t, 1), (stride, 1), (pad, 0)),
            nn.BatchNorm2d(cout), nn.Dropout(dropout),
        )
        if not residual:
            self.res = None
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.edge = nn.Parameter(torch.ones(*a_shape))

    def forward(self, x, a):
        res = 0 if self.res is None else self.res(x)
        n, _, t, v = x.shape
        y = self.gcn(x).view(n, self.k, -1, t, v)
        y = torch.einsum("nkctv,kvw->nctw", y, a * self.edge).contiguous()
        return F.relu(self.tcn(y) + res)


def pair_relations(pos: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """pos (N,2,T,V,2)、present (N,T,2) → 逐幀雙人關係特徵 (N,T,8)。"""
    p = pos.permute(0, 4, 2, 3, 1)                       # (N,M,T,V,2)
    hip = (p[:, :, :, L_HIP] + p[:, :, :, R_HIP]) / 2    # (N,M,T,2)
    torso = (p[:, :, :, L_SH] + p[:, :, :, R_SH] + 2 * hip) / 4
    both = (present[..., 0] & present[..., 1]).float()   # (N,T)
    d = torch.linalg.norm(hip[:, 0] - hip[:, 1], dim=-1) * both
    approach = torch.zeros_like(d)
    approach[:, 1:] = -(d[:, 1:] - d[:, :-1]) * both[:, 1:] * both[:, :-1]
    wr = p[:, :, :, [L_WR, R_WR]]                        # (N,M,T,2,2)
    w0 = torch.linalg.norm(wr[:, 0] - torso[:, 1, :, None], dim=-1).min(dim=-1).values
    w1 = torch.linalg.norm(wr[:, 1] - torso[:, 0, :, None], dim=-1).min(dim=-1).values
    wmin = torch.minimum(w0, w1) * both
    wv = torch.zeros(p.shape[0], 2, p.shape[2], device=p.device)
    wv[:, :, 1:] = torch.linalg.norm(wr[:, :, 1:] - wr[:, :, :-1], dim=-1).max(dim=-1).values
    pres = present.float().permute(0, 2, 1)              # (N,2,T)
    wv = wv * pres
    wv_hi, wv_lo = wv.max(dim=1).values, wv.min(dim=1).values
    return torch.stack([d, approach, wmin, wv_hi, wv_lo, both, pres.max(1).values, pres.min(1).values], dim=-1)


class PairInteractionNet(nn.Module):
    def __init__(self, num_action: int = 2, num_index: int = 9, num_point: int = NUM_JOINTS, width: int = 32,
                 dropout: float = 0.3, rnn_hidden: int = 64, x_embed: int = 32):
        super().__init__()
        a = torch.tensor(build_spatial_adjacency(num_point), dtype=torch.float32)
        self.register_buffer("A", a)
        self.register_buffer("parent", torch.tensor(_parents(num_point), dtype=torch.long))
        self.cin = 6
        self.data_bn = nn.BatchNorm1d(self.cin * num_point)
        w = width
        cfg = [(self.cin, w, 1, False), (w, w, 1, True), (w, 2 * w, 2, True), (2 * w, 2 * w, 1, True),
               (2 * w, 4 * w, 2, True), (4 * w, 4 * w, 1, True)]
        self.units = nn.ModuleList(
            _Unit(ci, co, a.shape, stride=s, dropout=0.0 if i == 0 else dropout, residual=r)
            for i, (ci, co, s, r) in enumerate(cfg))
        self.feat_dim = 4 * w
        self.x_proj = nn.Sequential(nn.Linear(num_index + NUM_REL, x_embed), nn.ReLU(inplace=True))
        self.rnn = nn.GRU(3 * self.feat_dim + x_embed, rnn_hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * rnn_hidden, num_action)

    def forward(self, skel: torch.Tensor, xseq: torch.Tensor) -> Dict[str, torch.Tensor]:
        n, _, t, v, m = skel.shape
        pos = skel[:, :2]                                              # (N,2,T,V,M)
        present = pos.abs().sum(dim=(1, 3)) > 0                        # (N,T,M)
        vel = torch.zeros_like(pos)
        vel[:, :, 1:] = pos[:, :, 1:] - pos[:, :, :-1]
        ok = (present[:, 1:] & present[:, :-1]).float()                # (N,T-1,M)
        vel[:, :, 1:] = vel[:, :, 1:] * ok[:, None, :, None, :]
        bone = (pos - pos[:, :, :, self.parent]) * present.float()[:, None, :, None, :]
        x = torch.cat([pos, vel * 4.0, bone], dim=1)                   # (N,6,T,V,M)

        x = x.permute(0, 4, 1, 3, 2).reshape(n * m, self.cin * v, t)   # (N·M, C·V, T)
        x = self.data_bn(x).view(n * m, self.cin, v, t).permute(0, 1, 3, 2).contiguous()
        for u in self.units:
            x = u(x, self.A)
        f = x.mean(dim=3).view(n, m, self.feat_dim, -1)                # (N,M,C',T')
        fa, fb = f[:, 0], f[:, 1]
        sym = torch.cat([torch.maximum(fa, fb), (fa + fb) / 2, (fa - fb).abs()], dim=1)   # (N,3C',T')
        t_out = sym.shape[-1]

        rel = pair_relations(pos, present)                             # (N,T,8)
        aux = torch.cat([xseq, rel], dim=-1).transpose(1, 2)           # (N,17,T)
        aux = F.adaptive_avg_pool1d(aux, t_out).transpose(1, 2)        # (N,T',17)
        seq = torch.cat([sym.transpose(1, 2), self.x_proj(aux)], dim=-1)
        out, _ = self.rnn(seq)
        h = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        h = self.drop(h)
        return {"action_logits": self.head(h), "embedding": h}
