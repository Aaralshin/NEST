import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import math
from math import sqrt
from .SelfAttention_Family import *
from ....utils.masking import TriangularCausalMask, ProbMask
import numpy as np
from .Patch_layers import *
from torch import Tensor


class FFTLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.scale_factors = args.freq_factors
        self.n_scales = len(self.scale_factors)

    def forward(self, x):
        B, L, N = x.shape
        S = []
        x = x.permute(0, 2, 1)
        for scale_idx, scale_factor in enumerate(self.scale_factors):
            L_k = int(L * scale_factor)
            X_f_k = torch.fft.rfft(x, n=L_k, dim=-1)
            S.append(X_f_k.real.float())

        return S



class DataMoeProcessor(nn.Module):
    def __init__(self, args, seq_len):
        super().__init__()
        self.args = args
        data_splitNum = self.args.data_splitNum
        data_top_k = self.args.data_top_k
        freq_scales = len(self.args.freq_factors)
        self.top_k = data_top_k
        self.d_model = self.args.freq_d_model
        self.freq_scales = freq_scales
        self.data_splitNum = data_splitNum
        self.shared_top_k = self.args.shared_top_k
        shared_num = self.args.shared_num
        self.shared_num = shared_num

        self.sharedExpertlist = nn.ModuleList([])

        for _ in range(shared_num):
            self.sharedExpertlist.append(ExpertLayer(args=args, input_len=seq_len))

        self.fft_processor = FFTLayer(args=args)

        self.moeProccessors = nn.ModuleList([FreqMoeProcessor(args=args, seq_len=seq_len, fft_processor=self.fft_processor, sharedExpertList=self.sharedExpertlist) for _ in range(data_splitNum)])

        self.expertList = nn.ModuleList([])

        for moeProcessor in self.moeProccessors:
            self.expertList.extend(moeProcessor.experts)


    def getTrainableParams(self, mode):
        if mode >= 0:
            return self.moeProccessors[mode].parameters()

        else:
            return []

    def forward(self, x, mode, router_score, shared_score):
        if mode >= 0:
            output = self.moeProccessors[mode](x, router_score, shared_score)
        else:
            B, L, N = x.shape
            S = self.fft_processor(x)
            x = x.permute(0, -1, 1)
            x_shared = x
            x = x.reshape(-1, L)
            gate_scores = router_score.reshape(router_score.shape[0] * router_score.shape[1] * router_score.shape[2], router_score.shape[3])


            top_k_scores, top_k_indices = torch.topk(gate_scores, self.top_k, dim=-1)
            top_k_scores /= top_k_scores.sum(dim=-1, keepdim=True)
            top_k_scores = top_k_scores.to(x.dtype)

            final_hidden_states = torch.zeros((B * N, self.d_model), dtype=x.dtype, device=x.device)

            expert_mask = torch.nn.functional.one_hot(top_k_indices, num_classes=self.freq_scales * self.data_splitNum).to(x.dtype).permute(2, 1, 0)

            for expert_idx, expert in enumerate(self.expertList):
                scale_idx = expert_idx % self.freq_scales
                expert_input = S[scale_idx]


                expert_hidden_state = expert(expert_input).reshape(-1, self.d_model)


                idx, top_x = torch.where(expert_mask[expert_idx])


                current_expert_output = expert_hidden_state[None, top_x] * top_k_scores[top_x, idx, None]


                final_hidden_states.index_add_(0, top_x, current_expert_output.squeeze(0))

            shared_gate_scores = shared_score.reshape(shared_score.shape[0] * shared_score.shape[1] * shared_score.shape[2], shared_score.shape[3])

            shared_top_scores, shared_top_indices = torch.topk(shared_gate_scores, self.shared_top_k, dim=-1)
            shared_top_scores = shared_top_scores.to(x.dtype)

            shared_expert_mask = torch.nn.functional.one_hot(shared_top_indices, num_classes=self.data_splitNum).to(x.dtype).permute(2, 1, 0)

            for expert_idx, expert in enumerate(self.sharedExpertlist):
                expert_hidden_state = expert(x_shared).reshape(-1, self.d_model)


                idx, top_x = torch.where(shared_expert_mask[expert_idx])


                current_expert_output = expert_hidden_state[None, top_x] * shared_top_scores[top_x, idx, None]


                final_hidden_states.index_add_(0, top_x, current_expert_output.squeeze(0))

            output = final_hidden_states.reshape(B, N, -1)

        return output


class FreqMoeProcessor(nn.Module):
    def __init__(self, args, seq_len, fft_processor, sharedExpertList):
        super().__init__()
        self.args = args
        self.n_scales = len(self.args.freq_factors)
        self.top_k = args.freq_top_k
        shared_num = args.shared_num
        self.shared_num = shared_num
        self.shared_top_k = args.shared_top_k
        self.d_model = args.freq_d_model

        self.fft_processor = fft_processor

        self.experts = nn.ModuleList(
            [ExpertLayer(
                args=args,
                input_len= (int(seq_len * scale_factor) // 2 + 1),
            ) for scale_factor in args.freq_factors]
        )

        self.sharedExpertList = sharedExpertList

    def forward(self, x, router_score, shared_score):
        B, L, N = x.shape
        S = self.fft_processor(x)

        x = x.permute(0, -1, 1)
        x_shared = x
        x = x.reshape(-1, L)
        router_score = router_score.reshape(router_score.shape[0] * router_score.shape[1] * router_score.shape[2], router_score.shape[3])
        gate_scores = torch.ones_like(router_score)

        shared_score = shared_score.reshape(shared_score.shape[0] * shared_score.shape[1] * shared_score.shape[2], shared_score.shape[3])
        shared_gate_scores = torch.ones_like(shared_score)

        combined_scores = torch.cat([gate_scores, shared_gate_scores], dim=1)

        combined_scores = F.softmax(combined_scores, dim=1)

        gate_scores = combined_scores[:, :gate_scores.shape[1]]
        shared_gate_scores = combined_scores[:, gate_scores.shape[1]:]

        top_k_scores, top_k_indices = torch.topk(gate_scores, self.top_k, dim=-1)
        top_k_scores /= top_k_scores.sum(dim=-1, keepdim=True)
        top_k_scores = top_k_scores.to(x.dtype)

        final_hidden_states = torch.zeros((B * N, self.args.freq_d_model), dtype=x.dtype, device=x.device)

        expert_mask = torch.nn.functional.one_hot(top_k_indices, num_classes=self.n_scales).to(x.dtype).permute(2, 1, 0)


        for scale_idx, scale_factor in enumerate(self.args.freq_factors):
            expert = self.experts[scale_idx]
            expert_input = S[scale_idx]


            expert_hidden_state = expert(expert_input).reshape(-1, self.args.freq_d_model)


            idx, top_x = torch.where(expert_mask[scale_idx])


            current_expert_output = expert_hidden_state[None, top_x] * top_k_scores[top_x, idx, None]


            final_hidden_states.index_add_(0, top_x, current_expert_output.squeeze(0))


        shared_top_scores, shared_top_indices = torch.topk(shared_gate_scores, self.shared_top_k, dim=-1)
        shared_top_scores = shared_top_scores.to(x.dtype)

        shared_expert_mask = torch.nn.functional.one_hot(shared_top_indices, num_classes=self.shared_num).to(x.dtype).permute(2, 1, 0)

        for expert_idx, expert in enumerate(self.sharedExpertList):
            expert_hidden_state = expert(x_shared).reshape(-1, self.d_model)


            idx, top_x = torch.where(shared_expert_mask[expert_idx])


            current_expert_output = expert_hidden_state[None, top_x] * shared_top_scores[top_x, idx, None]


            final_hidden_states.index_add_(0, top_x, current_expert_output.squeeze(0))

        return final_hidden_states.reshape(B, N, -1)


class ExpertLayer(nn.Module):
    def __init__(self, args, input_len, ffn_pre=False, ffn_res=True, bias=True, norm='BatchNorm', attn_type='FullAttention'):
        super().__init__()
        self.args = args

        d_model = args.freq_d_model
        d_ff = args.freq_d_ff
        self.ffn_pre = ffn_pre
        self.ffn_res = ffn_res
        if not self.ffn_pre:
            self.in_P = nn.Linear(input_len, d_model)

        else:
            self.in_P = nn.Conv1d(in_channels=input_len, out_channels=args.freq_d_ff, kernel_size=1)
            self.convff = nn.Conv1d(in_channels=args.freq_d_ff, out_channels=args.freq_d_model, kernel_size=1)

        if "full" in attn_type.lower():
            attn = FullAttention

        else:
            attn = ProbAttention

        self.AttentionHead = AttentionLayer(
            attention=attn(
                mask_flag=False,
                factor=args.freq_factor,
                attention_dropout=args.freq_dropout,
                output_attention=False
            ),
            d_model=args.freq_d_model,
            n_heads=args.freq_n_heads
        )

        self.activation = nn.ReLU() if args.freq_activation == "relu" else nn.GELU()
        self.dropout = nn.Dropout(args.freq_dropout)

        self.ff = nn.Sequential(nn.Linear(d_model, d_ff, bias=bias),
                                self.activation,
                                nn.Dropout(args.freq_dropout),
                                nn.Linear(d_ff, d_model, bias=bias))


        if "batch" in norm.lower():
            self.norm_attn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
        else:
            self.norm_attn = nn.LayerNorm(d_model)

        if "batch" in norm.lower():
            self.norm_ffn = nn.Sequential(Transpose(1,2), nn.BatchNorm1d(d_model), Transpose(1,2))
        else:
            self.norm_ffn = nn.LayerNorm(d_model)




    def forward(self, x):
        if self.ffn_pre:
            x = self.dropout(self.activation(self.in_P(x.transpose(-1, 1))))
            x = self.dropout(self.convff(x).transpose(-1, 1))

        else:
            x = self.dropout(self.in_P(x))

        x_res = x
        x, attn = self.AttentionHead(x, x, x, attn_mask=None)

        if not self.ffn_pre:
            x = self.norm_attn(self.dropout(x) + x_res)

            x_res = x
            x = self.ff(x)

            if self.ffn_res:
                x = self.dropout(x) + x_res

            x = self.norm_ffn(x)
        return x
