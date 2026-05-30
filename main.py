import os
import time
import logging
import json
from math import exp
import torch
import torch.nn as nn

from utils.Setup import setup
from utils.Optim import build_optimizer, p_schedule
from utils.Metric import Metrics
from dataLoader import create_dataloaders, GraphLoad
from config import parse_args

from model import CARD
from module import LossFunction


def train(args):
    train_dataloader, _, test_dataloader = create_dataloaders(args)
    graph_social, graph_interaction = GraphLoad(args)
    graph_social = graph_social.to(args.device)
    graph_interaction = graph_interaction.to(args.device)

    model = CARD(args)
    model = model.to(args.device)

    num_total_steps = len(train_dataloader) * args.max_epochs
    optimizer, scheduler = build_optimizer(args, model, num_total_steps)

    loss_function = LossFunction(
        initial_future_weight=args.future_weight,
        decay_rate=args.future_decay_rate,
        min_future_weight=args.min_future_weight,
        future_temperature=args.future_temperature,
    )

    step = 0
    start_time = time.time()
    best_t_score = -float('inf')
    best_test_scores = {}
    
    patience = args.early_stopping_patience
    patience_counter = 0

    print(f"Start training with Early Stopping (Patience={patience})...")

    for epoch in range(args.max_epochs):
        print('\n[ Training Epoch ', epoch, ']')

        current_tau = max(args.tau_min, args.tau_initial * exp(-args.tau_anneal_rate * epoch))
        p = p_schedule(args, epoch)

        loss_function.set_epoch(epoch)
    
        model.train()
        
        for batch in train_dataloader:
            optimizer.zero_grad(set_to_none=True)

            pred_user, label, loss = model(
                args, batch, graph_social, graph_interaction,
                current_tau, p, loss_fn=loss_function)
            if loss is None:
                raise RuntimeError("Expected training loss, but got None. Is the model in train() mode?")
            
            loss.backward()
            optimizer.step()
            scheduler.step()

            step += 1
            if step % args.print_steps == 0:
                time_per_step = (time.time() - start_time) / max(1, step)
                remaining_time = time_per_step * (num_total_steps - step)
                remaining_time = time.strftime('%H:%M:%S', time.gmtime(remaining_time))
                logging.info(f"Epoch {epoch} step {step} eta {remaining_time}: loss {loss:.3f}")

        t_scores = inference(args, model, test_dataloader, graph_social, graph_interaction)
        current_t_score = sum(t_scores.values())
        logging.info(
            "Epoch %d eval: tau=%.6f, p=%.6f, total=%.6f, %s",
            epoch, current_tau, p, current_t_score, _scores_to_str(t_scores),)

        if current_t_score > best_t_score:
            best_t_score = current_t_score
            patience_counter = 0 
            
            best_test_scores = t_scores
            
            torch.save({'model_state_dict': model.state_dict()}, f'{args.saved_model_path}/{args.dataset}.bin')
            logging.info(
                "New best at epoch %d (total=%.6f). Saved checkpoint to %s/%s.bin",
                epoch, best_t_score, args.saved_model_path, args.dataset,)
            
            print(' ----------Best Test Result---------')
            for metric in t_scores.keys():
                print(' ' + metric + ' ' + str(t_scores[metric]))
        else:
            patience_counter += 1
            print(f' [EarlyStopping] No improvement. Counter: {patience_counter}/{patience}')
            logging.info(
                "[EarlyStopping] No improvement at epoch %d. Counter: %d/%d (best_total=%.6f)",
                epoch, patience_counter, patience, best_t_score,)
            
            if patience_counter >= patience:
                print(f'\n[!] Early stopping triggered at epoch {epoch}.')
                logging.info("[EarlyStopping] Triggered at epoch %d", epoch)
                break

    print('\n -------Final Reported Result-------')
    if best_test_scores:
        for metric in best_test_scores.keys():
            print(' ' + metric + ' ' + str(best_test_scores[metric]))
        logging.info("Final best_total=%.6f, %s", best_t_score, _scores_to_str(best_test_scores))
    else:
        print("No model saved (metrics did not improve).")
        logging.info("Final: No model saved (metrics did not improve).")

    return best_test_scores, best_t_score


def inference(args, model, dataloader, graph_social, graph_interaction):
    model.eval()
    k_list = args.metric_k
    scores = {}
    for k in k_list:
        scores['hit@' + str(k)] = 0
        scores['map@' + str(k)] = 0
    
    n_total_words = 0
    metric_tool = Metrics(args)

    with torch.no_grad():
        for batch in dataloader:
            prediction, label, _ = model(args, batch, graph_social, graph_interaction)

            scores_batch, scores_len = metric_tool.compute_metric(prediction, label.contiguous().view(-1))
            n_total_words += scores_len
            for k in k_list:
                scores['hit@' + str(k)] += scores_batch['hit@' + str(k)] * scores_len
                scores['map@' + str(k)] += scores_batch['map@' + str(k)] * scores_len

    if n_total_words > 0:
        for k in k_list:
            scores['hit@' + str(k)] = scores['hit@' + str(k)] / n_total_words
            scores['map@' + str(k)] = scores['map@' + str(k)] / n_total_words

    return scores



def _configure_file_logging(args) -> str:
    run_ts = time.strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join(args.saved_log_path, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{args.dataset}_{run_ts}.log")

    root = logging.getLogger()

    for h in root.handlers:
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == os.path.abspath(log_file):
            return log_file

    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    root.addHandler(fh)
    return log_file


def _scores_to_str(scores: dict) -> str:
    parts = []
    for k in sorted(scores.keys()):
        v = scores[k]
        try:
            parts.append(f"{k}={float(v):.6f}")
        except Exception:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def main():
    args = parse_args()
    raw_cli_args = dict(vars(args))

    setup(args)

    os.makedirs(args.saved_model_path, exist_ok=True)
    log_file = _configure_file_logging(args)
    logging.info("Log file: %s", log_file)
    logging.info("CLI args (pre-setup): %s", json.dumps(raw_cli_args, ensure_ascii=False, sort_keys=True))
    logging.info("Resolved args (post-setup): %s", json.dumps(dict(vars(args)), ensure_ascii=False, sort_keys=True))
    train(args)


if __name__ == '__main__':
    main()
