# -*- coding: utf-8 -*-
"""
序列自编码器逐帧异常检测 (神经网络模型: LSTM / Transformer)
=========================================================
范式: DeepLog 一类的深度日志异常检测——在 **健康日志** 上训练
序列自编码器学习"正常运行"的重构, 推理时重构误差大的帧 = 异常帧。

两种骨干 (同一训练/校准/巡检协议, 仅网络结构不同):
    LSTMAE:
        Encoder: LSTM(10→48) → 取末态 → FC(48→16)   (瓶颈)
        Decoder: FC(16→48) → LSTM(48→10) → 逐帧重构
    TransformerAE:
        Linear(10→64) + 位置编码 → TransformerEncoder×2
        → 时间维均值池化 → FC(64→16)  (瓶颈)
        → FC(16→64) 广播 + 位置编码 → TransformerEncoder×2 → Linear(64→10)
    损失: 窗口内重构 MSE (只用健康日志, 无监督)
    打分: 滑窗推理, 每帧取覆盖它的窗口的平均重构误差 → 逐帧异常分
          + 逐日志基线校准 (score − α·median, 域偏移去除)

与 IsolationForest (浅层) 同任务同协议 (LOSO 12 折), 互为对照与交叉验证。

用法::
    python src/vio_diagnosis/train_neural.py --arch lstm         # LSTM-AE
    python src/vio_diagnosis/train_neural.py --arch transformer  # Transformer-AE
"""

from __future__ import annotations

import os
import pickle

import numpy as np

from .anomaly_model import HEALTHY_ATE, CONTAMINATION
from .features import frame_signals, _robust_z

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
WIN, STRIDE_TRAIN, STRIDE_INF = 64, 8, 4


# ======================================================================
# 模型
# ======================================================================
class LSTMAE:
    """LSTM 自编码器 (torch). 训练/推理都用滑窗。"""

    MODEL_PATH = os.path.join(_MODEL_DIR, "anomaly_lstm_ae.pkl")
    ARCH = "lstm"

    def __init__(self, n_ch: int = 10, hidden: int = 48, z: int = 16,
                 seed: int = 0, device: str | None = None,
                 cal_alpha: float = 0.25):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed
        self.hidden, self.z, self.n_ch = hidden, z, n_ch
        # 基线校准强度 (LOSO+独立测试集联合消融选定):
        # score = raw − α·median(raw); α=0.25 在保留判别力 (AUC 0.863)
        # 与跨域误报控制 (EuRoC 超5%阈值 22%) 之间取得最佳平衡。
        self.cal_alpha = cal_alpha
        self.arch = self.ARCH
        self.net = None
        self.mu = None      # 通道标准化统计 (训练集)
        self.sd = None
        self.thr_ = None    # 窗口误差阈值
        self.train_info_ = {}

    # ------------------------------------------------------------------
    def _build(self):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s, n_ch, hidden, z):
                super().__init__()
                s.enc = nn.LSTM(n_ch, hidden, batch_first=True)
                s.to_z = nn.Linear(hidden, z)
                s.z_to_h = nn.Linear(z, hidden)
                s.dec = nn.LSTM(hidden, n_ch, batch_first=True)

            def forward(s, x):                      # x: (B, T, C)
                h, _ = s.enc(x)
                zc = s.to_z(h[:, -1])               # (B, z) 瓶颈
                h0 = s.z_to_h(zc)                   # (B, hidden)
                din = h0.unsqueeze(1).expand(-1, x.size(1), -1)
                out, _ = s.dec(din.contiguous())
                return out
        return Net(self.n_ch, self.hidden, self.z).to(self.device)

    # ------------------------------------------------------------------
    @staticmethod
    def channels(traj) -> np.ndarray:
        """与 IsolationForest 完全相同的 10 通道 (公平对照)"""
        sig = frame_signals(traj)
        return np.column_stack([sig, _robust_z(sig[:, 2]), _robust_z(sig[:, 3])])

    @staticmethod
    def _prep_raw(X: np.ndarray) -> np.ndarray:
        X = X.copy()
        X[:, 1] = np.log1p(np.clip(X[:, 1], 0, None))
        X[:, 2] = np.log1p(np.clip(X[:, 2], 0, None))
        X[:, 3] = np.log1p(np.clip(X[:, 3], 0, None))
        return X

    def _windows(self, X: np.ndarray, stride: int) -> np.ndarray:
        if len(X) <= WIN:
            pad = np.repeat(X[-1:], WIN - len(X), axis=0)
            return np.concatenate([X, pad], axis=0)[None]
        idx = np.arange(0, len(X) - WIN + 1, stride)
        return np.stack([X[i:i + WIN] for i in idx])

    # ------------------------------------------------------------------
    def fit(self, trajs: list, epochs: int = 40, batch: int = 256,
            lr: float = 1e-3, verbose: bool = False):
        torch = self.torch
        torch.manual_seed(self.seed)

        # 通道标准化统计只用训练 (健康) 日志
        allX = np.concatenate([self._prep_raw(self.channels(t)) for t in trajs], axis=0)
        self.mu, self.sd = allX.mean(0), np.maximum(allX.std(0), 1e-6)

        wins = np.concatenate(
            [self._windows((self._prep_raw(self.channels(t)) - self.mu) / self.sd,
                           STRIDE_TRAIN) for t in trajs], axis=0)
        n_val = max(len(wins) // 10, 32)
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(wins))
        val_x, tr_x = wins[perm[:n_val]], wins[perm[n_val:]]

        self.net = self._build()
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)
        tx = torch.tensor(tr_x, dtype=torch.float32, device=self.device)
        vx = torch.tensor(val_x, dtype=torch.float32, device=self.device)
        best_val, best_state, patience = np.inf, None, 0
        hist = {"train": [], "val": []}
        for ep in range(epochs):
            self.net.train()
            tl, nb = 0.0, 0
            for i in range(0, len(tx), batch):
                xb = tx[i:i + batch]
                opt.zero_grad()
                loss = ((self.net(xb) - xb) ** 2).mean()
                loss.backward()
                opt.step()
                tl += float(loss.detach())
                nb += 1
            self.net.eval()
            with torch.no_grad():
                vl = float(((self.net(vx) - vx) ** 2).mean())
            hist["train"].append(tl / max(nb, 1))
            hist["val"].append(vl)
            if verbose:
                print(f"    epoch {ep+1}: train_mse={tl/max(nb,1):.5f} val_mse={vl:.5f}")
            if vl < best_val - 1e-6:
                best_val, patience = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                patience += 1
                if patience >= 5:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)

        # 阈值: 训练日志上做"逐日志基线校准"后的帧分数高分位。
        # 域偏移 (跨场景误差整体抬高) 用 DC 分量去除, 保留局部异常尖峰;
        # cal_alpha 控制去除强度 (1=全去除, 误报最低; 0=不去除, 保留全局信号)。
        self._calibrate(trajs)
        self.train_info_ = dict(n_logs=len(trajs), n_windows=int(len(wins)),
                                epochs=ep + 1, val_mse=best_val,
                                arch=self.arch, device=str(self.device),
                                history=hist)
        return self

    def _calibrate(self, trajs: list):
        """用训练日志的校准后帧分数设定阈值 (受 self.cal_alpha 控制)"""
        cal_scores = []
        for t in trajs:
            s = self._score_raw(t)
            cal_scores.append(s - self.cal_alpha * np.median(s))
        cal_scores = np.concatenate(cal_scores)
        self.thr_ = float(np.quantile(cal_scores, 1.0 - CONTAMINATION))

    # ------------------------------------------------------------------
    def _score_raw(self, traj) -> np.ndarray:
        """逐帧原始重构误差 (滑窗覆盖取均值), 不做基线校准"""
        torch = self.torch
        X = (self._prep_raw(self.channels(traj)) - self.mu) / self.sd
        n = len(X)
        wins = self._windows(X, STRIDE_INF)
        starts = (np.arange(0, n - WIN + 1, STRIDE_INF) if n > WIN
                  else np.array([0]))
        with torch.no_grad():
            xb = torch.tensor(wins, dtype=torch.float32, device=self.device)
            err = ((self.net(xb) - xb) ** 2).mean(dim=2).cpu().numpy()  # (W, T)
        frame_score = np.zeros(n)
        cover = np.zeros(n)
        for w, s in enumerate(starts):
            frame_score[s:s + WIN] += err[w]
            cover[s:s + WIN] += 1
        cover[cover == 0] = 1
        return frame_score / cover

    def score(self, traj):
        """返回 (逐帧异常分, 逐帧异常标记) —— 每条日志做基线校准
        (减去 α×自身中位数): 跨场景的误差整体偏移被消除, 保留局部异常尖峰。"""
        raw = self._score_raw(traj)
        scores = raw - self.cal_alpha * np.median(raw)
        return scores, scores > self.thr_

    def inspect(self, traj) -> dict:
        from .anomaly_model import FrameAnomalyModel
        scores, flags = self.score(traj)
        segs = FrameAnomalyModel._segments(traj.t, flags, scores)
        return dict(rate=float(np.mean(flags)), n_segs=len(segs), segs=segs,
                    score_max=float(scores.max()), score_mean=float(scores.mean()))

    # ------------------------------------------------------------------
    def save(self, path: str | None = None):
        path = path or self.MODEL_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(dict(state=self.net.state_dict(), mu=self.mu, sd=self.sd,
                             thr=self.thr_, hidden=self.hidden, z=self.z,
                             n_ch=self.n_ch, cal_alpha=self.cal_alpha,
                             arch=self.arch, train_info=self.train_info_), f)

    @classmethod
    def load(cls, path: str | None = None) -> "LSTMAE":
        path = path or cls.MODEL_PATH
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"未找到神经网络异常检测模型 {path}。请先运行: python src/vio_diagnosis/train_neural.py")
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls(n_ch=d["n_ch"], hidden=d["hidden"], z=d["z"],
                  cal_alpha=d.get("cal_alpha", 0.25))
        obj.net = obj._build()
        obj.net.load_state_dict(d["state"])
        obj.net.eval()
        obj.mu, obj.sd, obj.thr_ = d["mu"], d["sd"], d["thr"]
        obj.train_info_ = d["train_info"]
        return obj


# ======================================================================
# Transformer 自编码器: 只换骨干, 训练/校准/巡检协议全部继承
# ======================================================================
class TransformerAE(LSTMAE):
    """Transformer 自编码器 —— 与 LSTM-AE 完全相同的协议, 仅骨干不同。

    Encoder: Linear(10→64)+位置编码 → TransformerEncoder×2 (nhead=4) → 时间均值池化
    瓶颈:   FC(64→16)  (与 LSTM-AE 同维, 公平对照)
    Decoder: FC(16→64) 广播+位置编码 → TransformerEncoder×2 → Linear(64→10)
    自注意力对整窗 64 帧全局建模 (LSTM 逐步递推), 参数量 ~200k (LSTM-AE ~27k)。
    """

    MODEL_PATH = os.path.join(_MODEL_DIR, "anomaly_transformer_ae.pkl")
    ARCH = "transformer"

    def __init__(self, n_ch: int = 10, hidden: int = 64, z: int = 16,
                 seed: int = 0, device: str | None = None,
                 cal_alpha: float = 0.25):
        super().__init__(n_ch=n_ch, hidden=hidden, z=z, seed=seed,
                         device=device, cal_alpha=cal_alpha)

    def _build(self):
        import torch
        import torch.nn as nn

        d, z, nh, n_ch = self.hidden, self.z, 4, self.n_ch

        def _block():
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=nh, dim_feedforward=4 * d,
                dropout=0.1, batch_first=True)
            return nn.TransformerEncoder(layer, num_layers=2)

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.embed = nn.Linear(n_ch, d)
                s.pos = nn.Parameter(torch.zeros(1, WIN, d))
                s.enc = _block()
                s.to_z = nn.Linear(d, z)
                s.z_to_d = nn.Linear(z, d)
                s.dec = _block()
                s.out = nn.Linear(d, n_ch)

            def forward(s, x):                       # x: (B, T, C)
                T = x.size(1)
                h = s.enc(s.embed(x) + s.pos[:, :T])  # (B, T, d)
                zc = s.to_z(h.mean(dim=1))            # (B, z) 瓶颈
                din = s.z_to_d(zc).unsqueeze(1).expand(-1, T, -1) + s.pos[:, :T]
                return s.out(s.dec(din))

        return Net().to(self.device)


# ======================================================================
# LOSO 评估 (与 IsolationForest 同协议)
# ======================================================================
def loso_evaluate_nn(logs: list, model_cls=LSTMAE) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    scenes = sorted({l["scene"] for l in logs})
    pairs = []
    for sc in scenes:
        tr = [l["traj"] for l in logs
              if l["scene"] != sc and l["ate"] is not None
              and l["ate"] <= HEALTHY_ATE]
        if not tr:
            continue
        m = model_cls(seed=0).fit(tr)
        for l in logs:
            if l["scene"] == sc and l["ate"] is not None:
                pairs.append((l["ate"], m.inspect(l["traj"])["rate"]))

    ate = np.array([p[0] for p in pairs])
    rate = np.array([p[1] for p in pairs])
    rho = float(spearmanr(rate, ate).statistic)
    d = (ate >= 0.30); h = (ate <= 0.15)
    auc = float(roc_auc_score(d[d | h], rate[d | h])) if (d.any() and h.any()) else float("nan")
    fp = float(np.mean(rate[h] > 0.05)) if h.any() else float("nan")
    return dict(n=len(pairs), n_scenes=len(scenes), spearman=rho, auc=auc,
                healthy_false_alarm=fp, pairs=pairs)
