from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "xlm-roberta-base"
    learning_rate: float = 2e-5
    train_epochs: int = 3
    batch_size: int = 16
    max_length: int = 256
    seed: int = 42
