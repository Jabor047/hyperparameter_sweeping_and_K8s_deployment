import glob
import mlflow
import os
import optuna
import torch
import torch.nn as nn

from mlflow.models.signature import infer_signature, ModelSignature
from optuna.trial import TrialState
from pathlib import Path
from torch.utils.data import DataLoader
from utils import (MaterialDataset,
                   MaterialClassifier,
                   train_epoch,
                   validate,
                   get_transforms,
                   setup_logger)

logger = setup_logger("hyperparameter_sweep")
MATERIALS = [
    "fabric",
    "foliage",
    "glass",
    "leather",
    "metal",
    "paper",
    "plastic",
    "stone",
    "water",
    "wood"]

class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False
    
    def __call__(self, train_loss, val_loss):
        if (val_loss - train_loss) > self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

def select_device() -> torch.device:
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    return torch.device("cpu")

def train_main(data_dir: str,
               epochs: int = 7,
               batch_size: int = 32,
               lr: float = 3e-4,
               device: str = None,
               mlfow_logging: bool = False,
               load_checkpoint: bool = False) -> float | tuple[float, str, ModelSignature]:

    # Set random seed
    torch.manual_seed(42)
    data_dir = Path(data_dir)

    # Create dataloaders
    train_dataset = MaterialDataset(
        data_dir / "train.txt",
        data_dir,
        transform=get_transforms("train")
    )
    val_dataset = MaterialDataset(
        data_dir / "val.txt",
        data_dir,
        transform=get_transforms("val")
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")

    # Create model
    logger.info("Loading DINOv2 model...")
    model = MaterialClassifier(num_classes=len(MATERIALS))
    model = model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # setup early stopping
    early_stopping = EarlyStopping(patience=5, min_delta=10)

    # Training loop
    best_val_acc = 0.0

    for epoch in range(epochs):
        logger.info(f"\nEpoch {epoch+1}/{epochs}")

        if load_checkpoint and epoch == 0:
            checkpoints = glob.glob(f"checkpoints/checkpoint_bs_{batch_size}_lr_{lr}_epoch.tar")
            if checkpoints:
                latest_checkpoint = max(checkpoints, key=os.path.getctime)
                logger.info(f"Loading checkpoint from {latest_checkpoint}")
                checkpoint = torch.load(latest_checkpoint, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                epoch = checkpoint['epoch']
                logger.info(f"Resuming training from epoch {epoch}")


        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        logger.info(f"saving checkpoint at epoch {epoch+1}")
        checkpoint_dict = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
        }

        if not os.path.exists("checkpoints"):
            os.makedirs("checkpoints")

        torch.save(checkpoint_dict, f"checkpoints/checkpoint_bs_{batch_size}_lr_{lr}_epoch.tar")

        early_stopping(train_loss, val_loss)
        if early_stopping.early_stop:
            logger.info("Early stopping triggered")
            break

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc

    logger.info(f"\nTraining complete! Best validation accuracy: {best_val_acc:.2f}%")

    if mlfow_logging:
        train_features, _ = next(iter(train_loader))
        signature = infer_signature(train_features.numpy(), best_val_acc)
        return best_val_acc, model, signature

    return best_val_acc


def get_or_create_experiment(experiment_name: str):
    if experiment := mlflow.get_experiment_by_name(experiment_name):
        return experiment.experiment_id
    else:
        return mlflow.create_experiment(experiment_name)

def objective(trial):

    # Hyperparameters to tune
    lr = trial.suggest_categorical("lr", [3e-5, 1e-2, 3e-4, 1e-3, 3e-3, 1e-4])
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    epochs = trial.suggest_int("epochs", 5, 10)

    best_accuracy = train_main(
        data_dir="data",
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device
    )

    trial.report(best_accuracy, step=epochs)

    # Handle pruning based on the intermediate value.
    if trial.should_prune():
        raise optuna.exceptions.TrialPruned()

    return best_accuracy

if __name__ == "__main__":
    
    global device
    device = select_device()
    
    logger.info(f"Using device: {device}")

    experiment_id = get_or_create_experiment("Material_Classification_Optimization")
    with mlflow.start_run(experiment_id=experiment_id, run_name="Hyperparameter_Sweep", nested=True):
        study = optuna.create_study(direction="maximize",
                                    storage="sqlite:///hyper_sweep.db",
                                    study_name="material_classification",
                                    load_if_exists=True)
        study.optimize(objective, n_trials=15, timeout=1200)

        pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
        complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

        logger.info("Study statistics: ")
        logger.info(f"  Number of finished trials: {len(study.trials)}")
        logger.info(f"  Number of pruned trials: {len(pruned_trials)}")
        logger.info(f"  Number of complete trials: {len(complete_trials)}")

        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_value", study.best_value)

        # {'lr': 0.003, 'batch_size': 16, 'epochs': 8} one of the best
        logger.info("Best trial:")
        trial = study.best_trial

        logger.info(f"  Value: {trial.value}")

        logger.info("  Params: ")
        for key, value in trial.params.items():
            logger.info(f"    {key}: {value}")
        
        _, model, sig = train_main(
            data_dir="data",
            epochs=trial.params["epochs"],
            batch_size=trial.params["batch_size"],
            lr=trial.params["lr"],
            device=device,
            mlfow_logging=True,
            load_checkpoint=True
        )

        mlflow.pytorch.log_model(model, "best_model", signature=sig)
        logger.info("\nExporting best model to TorchScript...")
        model.eval()
        example_input = torch.randn(1, 3, 224, 224, device=device)
        scripted_model = torch.jit.trace(model, example_input)
        mlflow.pytorch.log_model(scripted_model, name="scripted_model", signature=sig)
        

        