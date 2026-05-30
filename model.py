import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from dataLoader import dataProcess, build_prefix_user_indices, online_history_random_mask
from module import LightGCN, Fusion, MHA, ContextAwareProbe, dynamic_route


class CARD(nn.Module):
    def __init__(self, args):
        super(CARD, self).__init__()
        self.dim = args.dim
        self.user_num = args.user_num
        self.max_len = args.max_len 
        self.window_size = args.window_size 

        self.UserID = nn.Embedding(self.user_num, self.dim, padding_idx=0)
        self.PosID = nn.Embedding(self.max_len, self.dim) 
        
        self.GNN = LightGCN(args)
        self.MHA = MHA(args) 
        self.Fusion = Fusion(args)
        self.Predict = nn.Linear(self.dim, self.user_num)
        
        self.Probe = ContextAwareProbe(self.dim, num_anchors=args.num_anchors)
        
        self.stat_dim = 2
        self.num_noise_trials = getattr(args, "num_noise_trials", 32)
        self.router_input_dim = (self.dim * 3) + 1 + self.stat_dim
        
        self.router_gate = nn.Linear(self.router_input_dim, 4)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / sqrt(self.dim)
        for weight in self.parameters():
            if weight is not self.Probe.anchors:
                weight.data.uniform_(-stdv, stdv)
        nn.init.constant_(self.router_gate.bias, 0.0)
        nn.init.normal_(self.router_gate.weight, std=0.01)
    
    def forward(
        self, args, data, graph_social, graph_interaction,
        tau=1.0, p=0.10, loss_fn=None,):
        
        cascade, cas_mask, label, soc_deg, int_deg, dis = dataProcess(args, data)
        batch_size, seq_len = cascade.shape

        init_user = self.UserID.weight
        social_global = self.GNN(init_user, graph_social)
        interaction_global = self.GNN(init_user, graph_interaction)

        e_init = F.embedding(cascade, init_user, padding_idx=0)
        e_soc = F.embedding(cascade, social_global, padding_idx=0)
        e_int = F.embedding(cascade, interaction_global, padding_idx=0)
        e_fus = self.Fusion(e_soc, e_int)

        pos_indices = torch.arange(seq_len, device=cascade.device).unsqueeze(0).expand(batch_size, -1)
        pos_embedding = self.PosID(pos_indices)

        selected_embed, loss_ortho, loss_balance, loss_smo = dynamic_route(
            e_init=e_init,
            e_soc=e_soc,
            e_int=e_int,
            e_fus=e_fus,
            pos_embedding=pos_embedding,
            soc_deg=soc_deg,
            int_deg=int_deg,
            cas_mask=cas_mask,
            probe=self.Probe,
            router_gate=self.router_gate,
            window_size=self.window_size,
            cascade=cascade,
            h_soc_table=social_global,
            h_int_table=interaction_global,
            num_noise_trials=self.num_noise_trials,
            tau=tau,
            hard=True,
        )
        
        if self.training and p>0:
            selected_embed_in, cas_mask_in = online_history_random_mask(
                selected_embed, cas_mask, p)
        else:
            selected_embed_in, cas_mask_in = selected_embed, cas_mask

        matrix_d = dis
        if matrix_d is not None:
            matrix_d = matrix_d[:, :seq_len, :seq_len]
        h = self.MHA(selected_embed_in, cas_mask_in, matrix_d)
        logits = self.Predict(h)

        B, L, U = logits.size()
        logits = logits.view(B * L, U)
        prefix_indices = build_prefix_user_indices(cascade)
        mask = prefix_indices.ge(0)
        row = torch.arange(B * L, device=logits.device).unsqueeze(1).expand_as(prefix_indices)
        logits[row[mask], prefix_indices[mask]] = -1e9

        loss = None
        if self.training and (loss_fn is not None):
            batch_size = int(cascade.size(0))
            loss_main = loss_fn(logits, label, batch_size)
            loss = (
                loss_main
                + args.ortho_loss_weight * loss_ortho
                + args.balance_loss_weight * loss_balance
                + args.smoothing_loss_weight * loss_smo
            )

        return logits, label, loss
