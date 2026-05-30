import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F


class LightGCN(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dim = args.dim
        self.drop = nn.Dropout(0.5)

    @staticmethod
    def _sample_neighbors_by_target(
        edge_index: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if k <= 0:
            full_idx = torch.arange(edge_index.size(1), device=edge_index.device)
            return edge_index, full_idx

        num_edges = edge_index.size(1)
        if num_edges == 0:
            return edge_index, edge_index.new_empty((0,), dtype=torch.long)

        row, col = edge_index
        device = edge_index.device

        perm = torch.randperm(num_edges, device=device)

        col_perm = col[perm]
        order = torch.argsort(col_perm)
        col_sorted = col_perm[order]

        new_group = torch.ones(num_edges, dtype=torch.bool, device=device)
        if num_edges > 1:
            new_group[1:] = col_sorted[1:] != col_sorted[:-1]
        group_starts = torch.nonzero(new_group, as_tuple=False).flatten()
        group_ids = new_group.long().cumsum(dim=0) - 1
        rank_in_group = torch.arange(num_edges, device=device) - group_starts[group_ids]

        keep = rank_in_group < k
        selected = perm[order[keep]]
        return torch.stack([row[selected], col[selected]], dim=0), selected

    @staticmethod
    def _propagate_sum(
        x: torch.Tensor,
        edge_index: torch.Tensor,
        drop_layer: nn.Dropout | None = None,
    ) -> torch.Tensor:
        row, col = edge_index
        neighbor_embed = x[row]
        if drop_layer is not None:
            neighbor_embed = drop_layer(neighbor_embed)

        out = x.new_zeros(x.size(0), x.size(1))
        out.index_add_(0, col, neighbor_embed)
        return out / 3

    def forward(self, feature, Graph, sample_k: int = 500):
        x = F.normalize(feature, p=2, dim=1)
        edge_index = Graph.edge_index

        sampled_edge_index, _ = self._sample_neighbors_by_target(
            edge_index=edge_index, k=sample_k,)
        aggregated_neighbors = self._propagate_sum(
            x=x, edge_index=sampled_edge_index, drop_layer=self.drop,)
        x = x + aggregated_neighbors
        return x


def contextual_relevance_score(
    h: torch.Tensor,
    m_t: torch.Tensor,
    anchors: torch.Tensor,
    *,
    return_anchor_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    interaction = h * m_t
    inter_norm = F.normalize(interaction, p=2, dim=-1, eps=1e-8)
    anchors_norm = F.normalize(anchors, p=2, dim=-1, eps=1e-8)
    anchor_scores = torch.matmul(inter_norm, anchors_norm.t())
    phi = anchor_scores.max(dim=-1).values
    if return_anchor_scores:
        return phi, anchor_scores
    return phi


def build_prefix_appearance_mask(
    cascade: torch.Tensor,
    num_users: int,
    padding_idx: int = 0,
) -> torch.Tensor:
    one_hot = F.one_hot(cascade.clamp(min=0), num_classes=num_users).to(torch.bool)
    if padding_idx >= 0:
        one_hot[..., padding_idx] = False
    return torch.cumsum(one_hot.to(torch.int8), dim=1).bool()


def sample_eligible_background_users(
    prefix_mask: torch.Tensor,
    num_trials: int,
    padding_idx: int = 0,
) -> torch.Tensor:
    eligible = ~prefix_mask
    if padding_idx >= 0:
        eligible[..., padding_idx] = False

    batch_size, seq_len, num_users = eligible.shape
    flat_eligible = eligible.view(batch_size * seq_len, num_users).float()
    counts = flat_eligible.sum(dim=-1)
    safe_counts = counts.clamp(min=1.0)
    probs = flat_eligible / safe_counts.unsqueeze(-1)

    sampled = torch.multinomial(probs, num_trials, replacement=True)
    return sampled.view(batch_size, seq_len, num_trials)


def compute_consensus_score(
    cascade: torch.Tensor,
    context_seq: torch.Tensor,
    h_soc_table: torch.Tensor,
    h_int_table: torch.Tensor,
    anchors: torch.Tensor,
    num_trials: int = 32,
    padding_idx: int = 0,
    cas_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    device = cascade.device
    num_users = h_soc_table.size(0)

    target_soc = h_soc_table[cascade]
    target_int = h_int_table[cascade]

    phi_target_soc = contextual_relevance_score(target_soc, context_seq, anchors)
    phi_target_int = contextual_relevance_score(target_int, context_seq, anchors)

    prefix_mask = build_prefix_appearance_mask(cascade, num_users, padding_idx)
    bg_ids = sample_eligible_background_users(prefix_mask, num_trials, padding_idx)

    bg_soc = h_soc_table[bg_ids]
    bg_int = h_int_table[bg_ids]
    ctx_bg = context_seq.unsqueeze(2)

    phi_bg_soc = contextual_relevance_score(bg_soc, ctx_bg, anchors)
    phi_bg_int = contextual_relevance_score(bg_int, ctx_bg, anchors)

    delta_soc = phi_target_soc.unsqueeze(-1) - phi_bg_soc
    delta_int = phi_target_int.unsqueeze(-1) - phi_bg_int
    trial_pass = (delta_soc > 0) & (delta_int > 0)
    alpha = trial_pass.float().mean(dim=-1, keepdim=True)

    if cas_mask is not None:
        alpha = alpha.masked_fill(cas_mask.unsqueeze(-1), 0.0)
    return alpha


class ContextAwareProbe(nn.Module):
    def __init__(self, dim, num_anchors=16):
        super(ContextAwareProbe, self).__init__()
        self.dim = dim
        self.num_anchors = num_anchors
        self.anchors = nn.Parameter(torch.Tensor(num_anchors, dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.orthogonal_(self.anchors)

    def forward(self, source_embed, context_embed):
        ortho_loss = torch.tensor(0.0, device=source_embed.device)
        if self.training:
            anchors_norm = F.normalize(self.anchors, p=2, dim=-1, eps=1e-8)
            gram = torch.matmul(anchors_norm, anchors_norm.t())
            identity = torch.eye(self.num_anchors, device=source_embed.device)
            ortho_loss = torch.norm(gram - identity, p='fro')

        return ortho_loss


def get_windowed_context(sequence_emb: torch.Tensor, window_size: int) -> torch.Tensor:
    x = sequence_emb.permute(0, 2, 1)
    pad_len = window_size - 1
    x_padded = F.pad(x, (pad_len, 0), mode='constant', value=0)
    avg_context = F.avg_pool1d(x_padded, kernel_size=window_size, stride=1)
    avg_context = avg_context.permute(0, 2, 1)
    final_context = torch.roll(avg_context, shifts=1, dims=1)
    final_context[:, 0, :] = sequence_emb[:, 0, :] 
    return final_context


def get_routing_weights(router_gate: nn.Module, router_input: torch.Tensor, tau: float, hard: bool = True,):
    logits = router_gate(router_input)
    soft_probs = F.softmax(logits, dim=-1)
    weights = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
    return weights, soft_probs


def compute_balance_loss(soft_probs: torch.Tensor, cas_mask: torch.Tensor) -> torch.Tensor:
    active_probs = soft_probs[~cas_mask] 
    if active_probs.numel() == 0:
        return torch.tensor(0.0, device=soft_probs.device)

    avg_prob_distribution = active_probs.mean(dim=0)  
    eps = 1e-8
    return (avg_prob_distribution * torch.log(avg_prob_distribution + eps)).sum()


def compute_smoothing_loss(soft_probs: torch.Tensor, cas_mask: torch.Tensor) -> torch.Tensor:
    seq_len = soft_probs.size(1)
    if seq_len < 2:
        return torch.tensor(0.0, device=soft_probs.device)

    pi_t = soft_probs[:, :-1, :]
    pi_tp1 = soft_probs[:, 1:, :]
    valid_pair = (~cas_mask[:, :-1]) & (~cas_mask[:, 1:])
    if not valid_pair.any():
        return torch.tensor(0.0, device=soft_probs.device)

    eps = 1e-8
    kl = F.kl_div(
        (pi_tp1 + eps).log(),
        pi_t,
        reduction="none",
    ).sum(dim=-1)
    return kl[valid_pair].mean()


def dynamic_route(
    e_init: torch.Tensor,
    e_soc: torch.Tensor,
    e_int: torch.Tensor,
    e_fus: torch.Tensor,
    pos_embedding: torch.Tensor,
    soc_deg: torch.Tensor,
    int_deg: torch.Tensor,
    cas_mask: torch.Tensor,
    probe: nn.Module,
    router_gate: nn.Module,
    window_size: int,
    cascade: torch.Tensor,
    h_soc_table: torch.Tensor,
    h_int_table: torch.Tensor,
    num_noise_trials: int = 32,
    tau: float = 1.0,
    hard: bool = True,
):
    context_seq = get_windowed_context(e_init, window_size)

    loss_probe_soc = probe(e_soc, context_seq)
    loss_probe_int = probe(e_int, context_seq)
    loss_ortho = loss_probe_soc + loss_probe_int

    consensus_score = compute_consensus_score(
        cascade=cascade,
        context_seq=context_seq,
        h_soc_table=h_soc_table,
        h_int_table=h_int_table,
        anchors=probe.anchors,
        num_trials=num_noise_trials,
        padding_idx=0,
        cas_mask=cas_mask,
    )

    stats_feat = torch.stack([soc_deg, int_deg], dim=-1)
    router_input = torch.cat(
        [
            e_init,
            context_seq,
            pos_embedding,
            consensus_score,
            stats_feat,
        ],
        dim=-1,
    )
    weights, soft_probs = get_routing_weights(router_gate, router_input, tau=tau, hard=hard)

    candidates = torch.stack([e_init, e_soc, e_int, e_fus], dim=-1)
    selected_embed = torch.einsum('bldn, bln -> bld', candidates, weights)

    loss_balance = compute_balance_loss(soft_probs, cas_mask)
    loss_smo = compute_smoothing_loss(soft_probs, cas_mask)

    return selected_embed, loss_ortho, loss_balance, loss_smo


class PositionEmbedding(nn.Module):
    def __init__(self, args):
        super(PositionEmbedding, self).__init__()
        self.dim = args.dim
        self.pos_embed = nn.Embedding(args.max_len, self.dim)
        self.Drop = nn.Dropout(args.dropout)

    def forward(self, seq_h):
        position_ids = torch.arange(0, seq_h.size(1), dtype=torch.long, device=seq_h.device)
        position_ids = position_ids.unsqueeze(0).expand(seq_h.size(0), -1)
        pe = self.pos_embed(position_ids)
        return self.Drop(pe)


class TrmEncoder(nn.Module):
    def __init__(self, input_size, d_k=128, d_v=128, n_heads=4, is_layer_norm=True, attn_dropout=0.1):
        super(TrmEncoder, self).__init__()
        self.n_heads = n_heads
        self.d_k = d_k if d_k is not None else input_size
        self.d_v = d_v if d_v is not None else input_size

        self.is_layer_norm = is_layer_norm
        if is_layer_norm:
            self.layer_norm = nn.LayerNorm(normalized_shape=input_size)

        self.W_q = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_k))
        self.W_k = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_k))
        self.W_v = nn.Parameter(torch.Tensor(input_size, n_heads * self.d_v))

        self.W_o = nn.Parameter(torch.Tensor(self.d_v * n_heads, input_size))
        self.linear1 = nn.Linear(input_size, input_size)
        self.linear2 = nn.Linear(input_size, input_size)

        self.dropout = nn.Dropout(attn_dropout)
        self.__init_weights__()

    def __init_weights__(self):
        init.xavier_normal_(self.W_q)
        init.xavier_normal_(self.W_k)
        init.xavier_normal_(self.W_v)
        init.xavier_normal_(self.W_o)

        init.xavier_normal_(self.linear1.weight)
        init.xavier_normal_(self.linear2.weight)

    def FFN(self, X):
        output = self.linear2(F.relu(self.linear1(X)))
        output = self.dropout(output)
        return output

    def scaled_dot_product_attention(self, Q, K, V, attn_mask, attn_bias=None, epsilon=1e-6):
        temperature = self.d_k ** 0.5
        Q_K = torch.einsum("bqd,bkd->bqk", Q, K) / (temperature + epsilon)

        pad_mask = attn_mask.unsqueeze(dim=-1).expand(-1, -1, K.size(1))
        causal_mask = torch.triu(torch.ones(pad_mask.size(), device=Q.device), diagonal=1).bool()
        mask_ = causal_mask | pad_mask
        Q_K = Q_K.masked_fill(mask_, -2 ** 32 + 1)

        if attn_bias is not None:
            attn_bias = attn_bias.masked_fill(mask_, -2 ** 32 + 1)
            attn_weight = F.softmax(Q_K, dim=-1) + F.softmax(attn_bias, dim=-1)
        else:
            attn_weight = F.softmax(Q_K, dim=-1)

        attn_weight = self.dropout(attn_weight)
        return attn_weight @ V

    def multi_head_attention(self, Q, K, V, mask, bias=None):
        bsz, q_len, _ = Q.size()
        bsz, k_len, _ = K.size()
        bsz, v_len, _ = V.size()

        Q_ = Q.matmul(self.W_q).view(bsz, q_len, self.n_heads, self.d_k)
        K_ = K.matmul(self.W_k).view(bsz, k_len, self.n_heads, self.d_k)
        V_ = V.matmul(self.W_v).view(bsz, v_len, self.n_heads, self.d_v)

        Q_ = Q_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_k)
        K_ = K_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, k_len, self.d_k)
        V_ = V_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, v_len, self.d_v)

        mask = mask.unsqueeze(dim=1).expand(-1, self.n_heads, -1)
        mask = mask.reshape(-1, mask.size(-1))
        if bias is not None:
            bias = bias.unsqueeze(dim=1).expand(-1, self.n_heads, -1, -1)
            bias = bias.reshape(-1, mask.size(-1), mask.size(-1))

        V_att = self.scaled_dot_product_attention(Q_, K_, V_, mask, bias)
        V_att = V_att.view(bsz, self.n_heads, q_len, self.d_v)
        V_att = V_att.permute(0, 2, 1, 3).contiguous().view(bsz, q_len, self.n_heads * self.d_v)

        output = self.dropout(V_att.matmul(self.W_o))
        return output

    def forward(self, Q, K, V, mask, bias=None):
        V_att = self.multi_head_attention(Q, K, V, mask, bias)

        if self.is_layer_norm:
            X = self.layer_norm(Q + V_att)
            output = self.layer_norm(self.FFN(X) + X)
        else:
            X = Q + V_att
            output = self.FFN(X) + X
        return output


class Fusion(nn.Module):
    def __init__(self, args):
        super(Fusion, self).__init__()
        self.dim = args.dim
        self.W1 = nn.Linear(self.dim, self.dim)
        self.W2 = nn.Linear(self.dim, self.dim)
        self.drop = nn.Dropout(args.dropout)

    def forward(self, h1, h2):
        a = self.drop(torch.sigmoid(self.W1(h1) + self.W2(h2)))
        h = (1 - a) * h1 + a * h2
        return h


class SSAN(nn.Module):
    def __init__(self, args):
        super(SSAN, self).__init__()
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.max_len = args.max_len

        self.W1 = nn.Linear(self.max_len, self.max_len * 2)
        self.W2 = nn.Linear(self.max_len * 2, self.max_len)
        
        self.PE = PositionEmbedding(args)
        self.Encoder = TrmEncoder(input_size=args.dim, n_heads=self.n_heads, attn_dropout=args.dropout)
        self.drop = nn.Dropout(args.dropout)

    def StrSphere(self, dis_matrix):
        ex = torch.ones_like(dis_matrix) * 2.718
        Psi = 1 / torch.log(dis_matrix + ex)
        Psi = self.W2(torch.relu(self.W1(Psi)))
        return Psi

    def forward(self, seq_h, pad_mask, matrix_d=None):
        Psi = self.StrSphere(matrix_d) if matrix_d is not None else None

        seq_h = seq_h + self.PE(seq_h)

        seq_h = self.Encoder(self.drop(seq_h), seq_h, seq_h, pad_mask, Psi)
        return self.drop(seq_h)


class TCAN(nn.Module):
    def __init__(self, args):
        super(TCAN, self).__init__()
        self.dim = args.dim
        self.ws = args.window_size

        self.Encoder = TrmEncoder(input_size=self.dim, n_heads=args.n_heads, attn_dropout=args.dropout)
        self.Stage_Agg = Fusion(args)
        self.drop = nn.Dropout(args.dropout)

    def stageDivision(self, inputs):
        cumsum_inputs = torch.cumsum(inputs, dim=1)
        i_clone = inputs.clone()
        i_clone[:, self.ws:, :] = cumsum_inputs[:, :-self.ws, :]
        current_stage = cumsum_inputs - i_clone

        Sk = self.Stage_Agg(inputs, current_stage)
        return self.drop(Sk)

    def forward(self, inputs, mask):
        query = self.stageDivision(inputs)
        x = self.Encoder(query, inputs, inputs, mask)
        return self.drop(x)


class MHA(nn.Module):
    def __init__(self, args):
        super(MHA, self).__init__()
        self.dim = args.dim
        self.n_heads = args.n_heads

        self.SSAN = SSAN(args)
        self.TCAN = TCAN(args)
        self.Fusion = Fusion(args)
        
        self.drop = nn.Dropout(args.dropout)

    def forward(self, seq_h, pad_mask, matrix_d=None):
        ssan_out = self.SSAN(seq_h, pad_mask, matrix_d)
        tcan_out = self.TCAN(seq_h, pad_mask)
        h = self.Fusion(ssan_out, tcan_out)
        
        return self.drop(h)


class Post_Fusion(nn.Module):
    def __init__(self, args):
        super(Post_Fusion, self).__init__()
        self.dim = args.dim
        self.W1 = nn.Linear(self.dim, self.dim)
        self.W2 = nn.Linear(self.dim, self.dim)
        self.drop = nn.Dropout(args.dropout)

    def forward(self, h1, h2):
        a = self.drop(torch.sigmoid(self.W1(h1) + self.W2(h2)))
        h = (1-a) * h1 + a * h2
        return h


class Fusion(nn.Module):
    def __init__(self, args):
        super(Fusion, self).__init__()
        self.dim = args.dim
        
        self.gate_layer = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim),
            nn.Sigmoid()
        )

    def forward(self, embed_social, embed_interaction):
        combined = torch.cat([embed_social, embed_interaction], dim=-1)
        z = self.gate_layer(combined)
        fused = z * embed_social + (1 - z) * embed_interaction
        return fused


class LossFunction(nn.Module):

    def __init__(
        self,
        ignore_index=0,
        initial_future_weight=0.5,  
        decay_rate=0.99,            
        min_future_weight=0.1,   
        future_temperature=1.0, 
    ):
        super().__init__()
        self.ignore_index = ignore_index
        
        self.future_weight = initial_future_weight
        self.initial_future_weight = initial_future_weight
        self.decay_rate = decay_rate
        self.min_future_weight = min_future_weight
        self.temperature = future_temperature

        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self.future_weight = max(
            self.min_future_weight, 
            self.initial_future_weight * (self.decay_rate ** epoch)
        )
        
    @torch.no_grad()
    def _get_future_target(self, label, batch_size):
        B = batch_size
        L = label.size(0) // B
        label_2d = label.view(B, L)

        shifted = torch.full_like(label_2d, self.ignore_index)
        shifted[:, :-1] = label_2d[:, 1:]
        
        return shifted.view(-1)

    def forward(self, logits, label, current_batch_size):
        loss_t1 = self.criterion(logits, label)

        if self.future_weight <= 1e-4:
            return loss_t1

        target_t2 = self._get_future_target(label, int(current_batch_size))

        valid_mask = (target_t2 != self.ignore_index)
        if valid_mask.sum() > 0:
            soft_logits = logits[valid_mask] / self.temperature
            soft_targets = target_t2[valid_mask]
            
            loss_t2 = F.cross_entropy(soft_logits, soft_targets)

            return loss_t1 + self.future_weight * loss_t2
            
        return loss_t1
