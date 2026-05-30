import math
import torch
from torch.optim.lr_scheduler import LambdaLR


def schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=1.0, min_lr=1e-6, last_epoch=-1):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        cosine_lr = 0.5 * (1.0 + math.cos(math.pi * num_cycles * progress))
        return max(min_lr, cosine_lr)

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def build_optimizer(args, model, num_training_steps):
    optimizer = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-2)
    scheduler = schedule_with_warmup(optimizer, args.n_warmup_steps, num_training_steps)

    return optimizer, scheduler


def p_schedule(args, epoch, warm_ratio=0.3):
    total_epochs = args.max_epochs
    p_max = args.p_max
    warm_ratio = getattr(args, "p_warm_ratio", warm_ratio)
    warm_epochs = int(total_epochs * warm_ratio)
    
    if epoch < warm_epochs:
        return p_max * (epoch / max(1, warm_epochs))
    else:
        progress = (epoch - warm_epochs) / (total_epochs - warm_epochs)
        cosine_out = 0.5 * (1 + math.cos(math.pi * progress))
        return p_max * cosine_out