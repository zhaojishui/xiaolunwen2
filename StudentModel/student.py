import torch
import torch.nn as nn
import torch.nn.functional as F
from Models.bert import BertTextEncoder
from utils.transformer import TransformerEncoder


class studentmodel(nn.Module):
    def __init__(self, args):
        super(studentmodel, self).__init__()

        # ===== 基础配置 =====
        self.use_bert = args.use_bert
        if self.use_bert:
            self.text_model = BertTextEncoder(
                use_finetune=args.use_finetune,
                transformers=args.transformers,
                pretrained=args.pretrained
            )

        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d = args.dst_feature_dim_nheads[0]
        self.num_heads = args.dst_feature_dim_nheads[1]

        # ===== 投影 =====
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d, kernel_size=1)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d, kernel_size=1)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d, kernel_size=1)

        # ===== Missing Estimator =====
        self.missing_estimator_a = nn.Sequential(
            nn.Conv1d(self.d, self.d // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(self.d // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

        self.missing_estimator_v = nn.Sequential(
            nn.Conv1d(self.d, self.d // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(self.d // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # ===== 轻量补全模块（关键）=====
        self.impute_a = nn.Conv1d(self.d, self.d, kernel_size=1)
        self.impute_v = nn.Conv1d(self.d, self.d, kernel_size=1)

        # ===== Shared Encoder =====
        self.shared_encoder = TransformerEncoder(
            embed_dim=self.d,
            num_heads=self.num_heads,
            layers=1,
            attn_dropout=0.1,
            relu_dropout=0.1,
            res_dropout=0.1,
            embed_dropout=0.1,
            attn_mask=True
        )

        # ===== 解耦 =====
        self.s_proj = nn.Linear(self.d, self.d)
        self.c_proj = nn.Linear(self.d, self.d)

        # ===== Cross-modal =====
        self.cross_l = TransformerEncoder(self.d, self.num_heads, 1)
        self.cross_av = TransformerEncoder(self.d, self.num_heads, 1)

        # ===== 分类头 =====
        self.c_head = nn.Sequential(
            nn.Linear(self.d * 3, self.d),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.d, 1)
        )

        self.layer_norm = nn.LayerNorm(self.d * 3)
        self.fusion = nn.Sequential(
            nn.Linear(self.d * 3, self.d * 3),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.d * 3, 1)
        )

    def forward(self, text, audio, vision, mask_a=None, mask_v=None):
        """
        mask_a / mask_v:
        - 训练时用于辅助 loss
        - 测试时传 None
        """

        # ===== Text =====
        if self.use_bert:
            text = self.text_model(text)
        x_l = text.transpose(1, 2)

        # ===== Audio / Vision =====
        x_a = audio.transpose(1, 2)
        x_v = vision.transpose(1, 2)

        x_l = self.proj_l(x_l)
        x_a = self.proj_a(x_a)
        x_v = self.proj_v(x_v)

        B, _, T_a = x_a.shape
        _, _, T_v = x_v.shape

        # ===== Missing Estimation =====
        gate_a = self.missing_estimator_a(x_a)  # [B,1,T]
        gate_v = self.missing_estimator_v(x_v)

        # 防止过拟合：限制 gate 范围
        gate_a = gate_a.clamp(0, 0.5)
        gate_v = gate_v.clamp(0, 0.5)

        # ===== 用 text 引导补全（关键步骤）=====
        x_l_a = F.interpolate(x_l, size=T_a, mode='linear', align_corners=False)
        x_l_v = F.interpolate(x_l, size=T_v, mode='linear', align_corners=False)

        impute_a = self.impute_a(x_l_a)
        impute_v = self.impute_v(x_l_v)

        # ===== gate控制的残差补全（核心）=====
        x_a = x_a + gate_a * impute_a
        x_v = x_v + gate_v * impute_v

        # ===== 转 Transformer 格式 =====
        x_l = x_l.permute(2, 0, 1)
        x_a = x_a.permute(2, 0, 1)
        x_v = x_v.permute(2, 0, 1)

        # ===== Shared Encoding =====
        h_l = self.shared_encoder(x_l)
        h_a = self.shared_encoder(x_a)
        h_v = self.shared_encoder(x_v)

        # ===== 解耦 =====
        s_l, c_l = self.s_proj(h_l), self.c_proj(h_l)
        s_a, c_a = self.s_proj(h_a), self.c_proj(h_a)
        s_v, c_v = self.s_proj(h_v), self.c_proj(h_v)

        # ===== Cross-modal =====
        h_l_cross = self.cross_l(
            s_l,
            torch.cat([s_a, s_v], dim=0),
            torch.cat([s_a, s_v], dim=0)
        )

        h_av_cross = self.cross_av(
            torch.cat([s_a, s_v], dim=0),
            s_l,
            s_l
        )

        # ===== pooling =====
        h_l_final = h_l_cross[-1]
        h_a_final = h_av_cross[-1]
        h_v_final = h_av_cross[-1]

        # ===== shared pooling =====
        c_l_p = c_l.mean(dim=0)
        c_a_p = c_a.mean(dim=0)
        c_v_p = c_v.mean(dim=0)

        c_fusion = torch.cat([c_l_p, c_a_p, c_v_p], dim=1)
        logits_c = self.c_head(c_fusion)

        # ===== Fusion =====
        fusion = torch.cat([h_l_final, h_a_final, h_v_final], dim=1)
        fusion = self.layer_norm(fusion)

        out = self.fusion(fusion)

        # ===== Mask Auxiliary Loss =====
        loss_mask = None
        if (mask_a is not None) and (mask_v is not None):
            mask_a = (mask_a == 0).unsqueeze(1)[:, :, :T_a].float()
            mask_v = (mask_v == 0).unsqueeze(1)[:, :, :T_v].float()

            loss_mask = F.binary_cross_entropy(gate_a, mask_a) + \
                        F.binary_cross_entropy(gate_v, mask_v)

        return {
            "output_logit": out,
            "logits_c": logits_c,
            "c_l": c_l,
            "c_a": c_a,
            "c_v": c_v,
            "s_l": s_l,
            "s_a": s_a,
            "s_v": s_v,
            "gate_a": gate_a,
            "gate_v": gate_v,
            "loss_mask": loss_mask
        }