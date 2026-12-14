from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import wandb

def train_one_epoch(
    train_dataloader,
    model,
    device,
    optimizer,
    criterion,
):

    model.train()
    model.udmil.eval()
    model.rnn.train()

    total_loss = 0.0

    for batch in train_dataloader:

        images = batch["images"].to(device)

        bag_ids = batch["bag_ids"].to(device)
        scan_indices = batch["scan_indices"].to(device)
        bag_labels = batch["bag_labels"].to(device)

        # UDMIL + RNN
        # print("image.shape", images.shape)
        logits = model(
            images=images,
            bag_ids=bag_ids,
            scan_indices=scan_indices,
            num_bags=len(bag_labels),
        )

        # Bag-level loss
        loss = criterion(
            logits,
            bag_labels.long()
        )

        # Optimization
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        train_dataloader.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return total_loss / len(train_dataloader)


def val_one_epoch(
    val_dataloader,
    model,
    device,
):

    model.eval()
    model.udmil.eval()
    model.rnn.eval()

    total_loss = 0.0

    all_predictions = []
    all_labels = []

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for batch in val_dataloader:

            images = batch["images"].to(device)

            bag_ids = batch["bag_ids"].to(device)
            scan_indices = batch["scan_indices"].to(device)

            bag_labels = batch["bag_labels"].to(device)

            # CNN + RNN
            logits = model(
                images=images,
                bag_ids=bag_ids,
                scan_indices=scan_indices,
                num_bags=len(bag_labels),
            )

            loss = criterion(
                logits,
                bag_labels.long()
            )

            total_loss += loss.item()

            # Predicted bag labels
            predictions = torch.argmax(
                logits,
                dim=1
            )

            probs = torch.softmax(logits, dim=1)

            # print("Predictions:", predictions.tolist())
            # print("Labels:", bag_labels.tolist())

            # print(
            #     "Mean probability class 1:",
            #     probs[:, 1].mean().item()
            # )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                bag_labels.cpu().tolist()
            )

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    val_loss = total_loss / len(val_dataloader)

    return val_loss, f1, accuracy, cm



import os
import copy
import torch
import torch.nn as nn

from tqdm import tqdm


def RNN_trainer_all(
    train_loaders,
    val_loaders,
    device,
    epochs,
    early_stopping,
    model,
    learning_rate,
    checkpoint_dir,
    run
):

    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        checkpoint_dir,
        f"RNN_best.pth"
    )

    # --------------------------------
    # 1. Initialize CNN + RNN
    # --------------------------------

    for param in model.udmil.parameters():
        param.requires_grad = False

    for param in model.rnn.parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam(
            filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=learning_rate
    )

    for name, param in model.named_parameters():
        print(
            name,
            param.requires_grad
        )

    criterion = nn.CrossEntropyLoss()

    best_loss = float("+inf")
    best_val_f1 = float("-inf")
    best_val_acc = float("-inf")
    patience_counter = 0

    list_train_loss = []
    list_val_loss = []

    # --------------------------------
    # 2. Training loop
    # --------------------------------

    for epoch in range(epochs):

        train_bar = tqdm(
            train_loaders,
            desc=f"Train {epoch + 1}/{epochs}"
        )

        train_loss = train_one_epoch(
            train_dataloader=train_bar,
            model=model,
            device=device,
            optimizer=optimizer,
            criterion=criterion,
        )

        list_train_loss.append(train_loss)

        # --------------------------------
        # 3. Validation
        # --------------------------------

        val_bar = tqdm(
            val_loaders,
            desc=f" Val {epoch + 1}/{epochs}"
        )

        val_loss, val_f1, val_acc, cm = val_one_epoch(
            val_dataloader=val_bar,
            model=model,
            device=device,
        )

        list_val_loss.append(val_loss)

        print(
            f"| Epoch {epoch + 1}/{epochs} "
            f"| Train loss: {train_loss:.4f} "
            f"| Val loss: {val_loss:.4f} "
            f"| Val F1: {val_f1:.4f} "
            f"| Val Acc: {val_acc:.4f}"
        )

        wandb.log({
            "Epoch" : epoch + 1,
            "Train loss" : train_loss,
            "Val loss": val_loss,
            "Val F1": val_f1,
            "Val Acc": val_acc
        })

        # --------------------------------
        # 4. Best checkpoint
        # --------------------------------

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1

        if val_acc > best_val_acc:
            best_val_acc = val_acc
                    
        if val_loss < best_loss:

            best_loss = val_loss
            patience_counter = 0
                        
            torch.save(
                model.state_dict(),
                checkpoint_path
            )

        else:

            patience_counter += 1

        # --------------------------------
        # 5. Early stopping
        # --------------------------------

        if patience_counter >= early_stopping:

            print(
                f"Early stopping at epoch {epoch + 1}"
            )

            break

    # --------------------------------
    # 6. Load best model
    # --------------------------------

    run.log({
        "best_val_F1" : best_val_f1,
        "best_val_Acc": best_val_acc,
        "best_val_loss": best_loss
    })

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    )

    # Création d'un artifact W&B
    artifact = wandb.Artifact(
        name="rnn-best-model",
        type="model"
    )

    artifact.add_file("models/rnn/RNN_best.pth")

    # Envoi vers W&B
    run.log_artifact(artifact)

    best_weights = model
    best_f1_scores = best_val_f1


    return best_weights, best_f1_scores, list_train_loss, list_val_loss

