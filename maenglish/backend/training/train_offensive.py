import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(predict_output):
    labels = predict_output.label_ids
    predictions = np.argmax(predict_output.predictions, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "weighted_f1": f1_score(labels, predictions, average="weighted"),
    }


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            max_length=self.max_length,
        )
        encoded["labels"] = self.labels[index]
        return encoded

    def __len__(self):
        return len(self.labels)


class WeightedLossTrainer(Trainer):
    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weights = self.class_weights.to(outputs.logits.device)
        loss = functional.cross_entropy(outputs.logits, labels, weight=weights)
        return (loss, outputs) if return_outputs else loss


def choose_offensive_threshold(labels, probabilities):
    best_threshold = 0.5
    best_score = -1.0
    for threshold in np.arange(0.20, 0.81, 0.01):
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(labels, predictions, average="macro")
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def sample_split(frame, size, seed):
    if not size or size >= len(frame):
        return frame

    label_column = "offensive_label"
    fractions = frame[label_column].value_counts(normalize=True)
    sample_counts = (fractions * size).round().astype(int).clip(lower=1)
    while sample_counts.sum() > size:
        largest = sample_counts.idxmax()
        if sample_counts[largest] <= 1:
            break
        sample_counts[largest] -= 1
    while sample_counts.sum() < size:
        available = frame[label_column].value_counts() - sample_counts
        sample_counts[available.idxmax()] += 1

    sampled = [
        group.sample(
            n=min(int(sample_counts[label]), len(group)),
            random_state=seed,
        )
        for label, group in frame.groupby(label_column)
    ]
    return pd.concat(sampled).sample(frac=1, random_state=seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument(
        "--output-dir",
        default="saved_models/transformer/offensive",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
    )
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--dev-samples", type=int)
    parser.add_argument("--test-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    frame = pd.read_csv(args.data, encoding="utf-8")
    frame = frame.loc[frame["split"].isin(["train", "dev", "test"])].copy()
    train = frame.loc[frame["split"] == "train"].copy()
    dev = frame.loc[frame["split"] == "dev"].copy()
    test = frame.loc[frame["split"] == "test"].copy()
    train = sample_split(train, args.train_samples, args.seed)
    dev = sample_split(dev, args.dev_samples, args.seed)
    test = sample_split(test, args.test_samples, args.seed)

    label_names = sorted(train["offensive_label"].unique())
    label_to_id = {label: index for index, label in enumerate(label_names)}
    id_to_label = {str(index): label for label, index in label_to_id.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(label_names),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_rank,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query", "value"],
            modules_to_save=["classifier"],
        ),
    )
    train_labels = train["offensive_label"].map(label_to_id).tolist()
    dev_labels = dev["offensive_label"].map(label_to_id).tolist()
    test_labels = test["offensive_label"].map(label_to_id).tolist()

    train_dataset = TextDataset(
        train["text"].tolist(),
        train_labels,
        tokenizer,
        args.max_length,
    )
    dev_dataset = TextDataset(
        dev["text"].tolist(),
        dev_labels,
        tokenizer,
        args.max_length,
    )
    test_dataset = TextDataset(
        test["text"].tolist(),
        test_labels,
        tokenizer,
        args.max_length,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(label_names)),
        y=np.asarray(train_labels),
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=args.seed,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=args.gradient_checkpointing,
        report_to="none",
    )

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        class_weights=torch.tensor(class_weights, dtype=torch.float),
    )
    training_args.num_train_epochs = args.epochs
    training_args.gradient_accumulation_steps = args.gradient_accumulation_steps
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    trainer.train()

    dev_output = trainer.predict(dev_dataset)
    test_output = trainer.predict(test_dataset)
    offensive_index = label_to_id["Offensive"]
    dev_probabilities = torch.softmax(
        torch.tensor(dev_output.predictions),
        dim=-1,
    ).numpy()[:, offensive_index]
    test_probabilities = torch.softmax(
        torch.tensor(test_output.predictions),
        dim=-1,
    ).numpy()[:, offensive_index]
    threshold = choose_offensive_threshold(
        np.asarray(dev_labels),
        dev_probabilities,
    )
    test_predictions = (test_probabilities >= threshold).astype(int)
    report = classification_report(
        test_labels,
        test_predictions,
        labels=list(range(len(label_names))),
        target_names=label_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(test_labels, test_predictions).tolist()
    metrics = {
        "model": args.model,
        "training_method": (
            f"LoRA rank {args.lora_rank} with class-weighted cross entropy"
        ),
        "labels": label_names,
        "offensive_probability_threshold": threshold,
        "class_weights": class_weights.tolist(),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_length": args.max_length,
            "gradient_checkpointing": args.gradient_checkpointing,
            "seed": args.seed,
        },
        "split_sizes": {
            "train": len(train_dataset),
            "dev": len(dev_dataset),
            "test": len(test_dataset),
        },
        "development": compute_metrics(dev_output),
        "test_accuracy": accuracy_score(test_labels, test_predictions),
        "test_macro_f1": f1_score(test_labels, test_predictions, average="macro"),
        "test_weighted_f1": f1_score(test_labels, test_predictions, average="weighted"),
        "classification_report": report,
        "confusion_matrix": matrix,
    }

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
