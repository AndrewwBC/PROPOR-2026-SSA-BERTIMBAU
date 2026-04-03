"""
Funções auxiliares para treinamento do BERTimbau com BIO tagging.
Usadas por model.py e train_9b.py.
"""

import json
import os
import numpy as np
import pandas as pd
from seqeval.metrics import (
    f1_score, precision_score, recall_score, classification_report
)
from sklearn.metrics import accuracy_score, f1_score as sk_f1


# ---------------------------------------------------------------------------
# Tokenização e alinhamento de labels (word-level → subword-level)
# ---------------------------------------------------------------------------

def tokenize_and_align_labels(example: dict, tokenizer) -> dict:
    """
    Tokeniza uma lista de tokens com o tokenizer BERT e alinha os labels
    BIO para os subword tokens.

    - Primeiro subword de cada palavra: recebe o label da palavra
    - Subwords subsequentes: recebem -100 (ignorados na loss)
    - Tokens especiais ([CLS], [SEP]): recebem -100
    """
    tokenized = tokenizer(
        example["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=512,
    )

    labels    = []
    word_ids  = tokenized.word_ids()
    prev_word = None

    for word_id in word_ids:
        if word_id is None:
            labels.append(-100)
        elif word_id != prev_word:
            labels.append(example["tags"][word_id])
        else:
            labels.append(-100)
        prev_word = word_id

    tokenized["labels"] = labels
    return tokenized


# ---------------------------------------------------------------------------
# Estratificação
# ---------------------------------------------------------------------------

def get_majority_label(label_ids: list[int]) -> int:
    """Retorna o label mais frequente (excluindo -100) para estratificação."""
    valid = [l for l in label_ids if l != -100]
    if not valid:
        return 0
    return int(np.bincount(valid).argmax())


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def _bio_to_spans(label_seq: list[str]) -> list[tuple[str, int, int]]:
    """Converte sequência BIO em lista de spans (tipo, início, fim)."""
    spans   = []
    current = None
    start   = 0

    for i, label in enumerate(label_seq):
        if label.startswith("B-"):
            if current:
                spans.append((current, start, i))
            current = label[2:]
            start   = i
        elif label.startswith("I-") and current == label[2:]:
            pass  # continua o span
        else:
            if current:
                spans.append((current, start, i))
            current = None

    if current:
        spans.append((current, start, len(label_seq)))

    return spans


def compute_metrics(eval_preds, id2label: dict, labels_metric: list[str]) -> dict:
    """
    Calcula métricas span-level (seqeval) e token-level.

    labels_metric: lista de entidades base, e.g. ["HOLDER", "ASPECT", "EXP"]
    """
    preds_ids, label_ids = eval_preds

    # Se logits (3D), aplica argmax para obter IDs
    if hasattr(preds_ids, "ndim") and preds_ids.ndim == 3:
        preds_ids = np.argmax(preds_ids, axis=-1)

    # Remove padding (-100)
    true_labels = []
    pred_labels = []

    for pred_seq, label_seq in zip(preds_ids, label_ids):
        true_seq = []
        pred_seq_filtered = []
        for p, l in zip(pred_seq, label_seq):
            if l == -100:
                continue
            true_seq.append(id2label.get(int(l), "O"))
            pred_seq_filtered.append(id2label.get(int(p), "O"))
        true_labels.append(true_seq)
        pred_labels.append(pred_seq_filtered)

    # --- Span-level (seqeval) ---
    macro_span_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    macro_prec    = precision_score(true_labels, pred_labels, average="macro", zero_division=0)
    macro_rec     = recall_score(true_labels, pred_labels, average="macro", zero_division=0)

    report = classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)

    metrics = {
        "macro_span_f1":       macro_span_f1,
        "macro_span_precision": macro_prec,
        "macro_span_recall":   macro_rec,
    }

    # Métricas por entidade
    for entity in labels_metric:
        # Pode ser "HOLDER", "ASPECT" ou "EXP" — agrupa todas as tags do tipo
        entity_keys = [k for k in report if entity in k.upper()]
        if entity_keys:
            f1s = [report[k]["f1-score"] for k in entity_keys]
            ps  = [report[k]["precision"] for k in entity_keys]
            rs  = [report[k]["recall"]    for k in entity_keys]
            metrics[f"{entity.lower()}_f1"]        = float(np.mean(f1s))
            metrics[f"{entity.lower()}_precision"] = float(np.mean(ps))
            metrics[f"{entity.lower()}_recall"]    = float(np.mean(rs))
        else:
            metrics[f"{entity.lower()}_f1"]        = 0.0
            metrics[f"{entity.lower()}_precision"] = 0.0
            metrics[f"{entity.lower()}_recall"]    = 0.0

    # Polarity-specific F1
    for pol in ("NEG", "POS", "NEU"):
        pol_keys = [k for k in report if f"EXPRESSION-{pol}" in k.upper()]
        if pol_keys:
            metrics[f"F1_Span_{pol}"] = float(np.mean([report[k]["f1-score"] for k in pol_keys]))
        else:
            metrics[f"F1_Span_{pol}"] = 0.0

    # --- Token-level ---
    flat_true = [l for seq in true_labels for l in seq]
    flat_pred = [l for seq in pred_labels for l in seq]
    metrics["acc_token_level"]       = float(accuracy_score(flat_true, flat_pred))
    metrics["f1_token_level"]        = float(sk_f1(flat_true, flat_pred, average="macro", zero_division=0))
    metrics["precision_token_level"] = float(precision_score(true_labels, pred_labels, average="macro", zero_division=0))
    metrics["recall_token_level"]    = float(recall_score(true_labels, pred_labels, average="macro", zero_division=0))

    return metrics


# ---------------------------------------------------------------------------
# Coleta de métricas do Optuna trial
# ---------------------------------------------------------------------------

def collect_fold_metrics(trial) -> dict:
    metrics = {
        "trial_number": trial.number,
        "best_value":   trial.value,
        "cv_mean_score": trial.user_attrs.get("cv_mean_score"),
        "cv_std_score":  trial.user_attrs.get("cv_std_score"),
    }
    metrics.update(trial.params)
    for k, v in trial.user_attrs.items():
        if k not in metrics:
            metrics[k] = v
    return metrics


# ---------------------------------------------------------------------------
# Exportação de resultados
# ---------------------------------------------------------------------------

def export_all_results(study, results_df: pd.DataFrame, config: dict, results_dir: str):
    os.makedirs(results_dir, exist_ok=True)

    # CSV com métricas
    results_df.to_csv(os.path.join(results_dir, "best_trial_metrics.csv"), index=False)

    # Todos os trials
    trials_df = study.trials_dataframe()
    trials_df.to_csv(os.path.join(results_dir, "all_trials.csv"), index=False)

    # Config + melhor trial em JSON
    summary = {
        "config":      config,
        "best_trial":  study.best_trial.number,
        "best_value":  study.best_value,
        "best_params": study.best_params,
    }
    with open(os.path.join(results_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Resultados exportados para: {results_dir}")
