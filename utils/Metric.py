import torch

class Metrics(object):
    def __init__(self, args):
        super().__init__()
        self.PAD = 0
        self.k_list = sorted(args.metric_k)
    def compute_metric(self, y_prob, y_true):
        valid_mask = y_true != self.PAD
        y_prob_valid = y_prob[valid_mask]
        y_true_valid = y_true[valid_mask]
        scores_len = valid_mask.sum().item()

        max_k = self.k_list[-1]
        _, top_k_indices = torch.topk(y_prob_valid, k=max_k, dim=1)

        hits_mask = (top_k_indices == y_true_valid.unsqueeze(1))

        ranks = torch.arange(1, max_k + 1, device=y_true.device).unsqueeze(0)
        map_matrix = hits_mask.float() / ranks 

        scores = {}
        for k in self.k_list:
            hit_at_k = hits_mask[:, :k].any(dim=1)
            scores[f'hit@{k}'] = hit_at_k.float().mean().item()
            map_at_k = map_matrix[:, :k].sum(dim=1)
            scores[f'map@{k}'] = map_at_k.mean().item()

        return scores, scores_len