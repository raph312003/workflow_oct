import os
import copy

import torch.nn.functional as F
import torch

from src.oct_pipeline.udmil.trainings.losses import udmil_loss
from src.oct_pipeline.udmil.models.udmil.udmil import get_ensemble_predictions
from sklearn.metrics import f1_score, accuracy_score

from tqdm import tqdm
import wandb

def split_micro_batches(images, micro_batch_size=40):

    for start in range(0, len(images), micro_batch_size):

        end = min(start + micro_batch_size, len(images))

        yield images[start:end]

def print_mps_memory():
    allocated = torch.mps.current_allocated_memory()
    driver = torch.mps.driver_allocated_memory()
    max_memory = torch.mps.recommended_max_memory()

    print(
        f"MPS: {allocated / 1024**3:.2f} GB | "
        f"Driver: {driver / 1024**3:.2f} GB | "
        f"Max recommandé: {max_memory / 1024**3:.2f} GB"
    )

def train_one_epoch(
    train_dataloader,
    model,
    device,
    optimizer,
    reliability_manager,
    checkpoints,
    total_instances,
):

    model.train()

    # Garder les 20 premiers blocks en mode eval
    # for block in model.backbone.layer[:-4]:
        # block.eval()
    # Les couches dégelées en train
    # Les 4 derniers blocks restent en mode train
    

    # Les têtes restent en mode train
    # model.backbone.layer1.eval()
    # model.backbone.layer2.eval()
    # model.backbone.layer3.train()
    # model.backbone.layer4.train()
    model.backbone.eval()
    for block in model.backbone.blocks[-8:]:
        block.train()
    model.backbone.fc_norm.train()
    # model.backbone.layer1.eval()
    # model.backbone.layer2.eval()
    # model.backbone.layer3.train()
    # model.backbone.layer4.train()
    model.projection.train()
    model.classifier.train()
    

    total_loss = 0.0

    for batch in train_dataloader:

        images = batch["images"].to(device)

        # --------------------------------------------------
        # 1. Initialisation des labels propagés
        # --------------------------------------------------

        # Instance_labels [0,0,0,1,1,1] -> len(40)
        # probability que l'instance soit vrai [1,1,1,1,1,1] -> len(40) 1 partout
        instance_labels, initial_reliability = (
            reliability_manager.initialization_reliability(batch)
        )

        instance_labels = instance_labels.to(device).float()

        # --------------------------------------------------
        # 2. Mise à jour de Reliability R
        # --------------------------------------------------

        # On ne peux avoir 0 ou un seul checkpoint
        if len(checkpoints) >= 2:

            p_M = get_ensemble_predictions(
                model=model,
                checkpoints=checkpoints,
                images=images,
                device=device,
            )
        
            # for block in model.backbone.blocks[-4:]:
            #     block.train()
            
            
            model.backbone.eval()
            for block in model.backbone.blocks[-8:]:
                block.train()
            model.backbone.fc_norm.train()
            # model.backbone.layer1.eval()
            # model.backbone.layer2.eval()
            # model.backbone.layer3.train()
            # model.backbone.layer4.train()
            model.projection.train()
            model.classifier.train()

            # print("p_M", p_M)
            # print("p_M", p_M.shape)
            # P_M probabilité pour chaque instance
            # 2 ème ligne chaque modèle

            reliability = reliability_manager.update_reliability(
                batch=batch,
                p_M=p_M,
            )
            # print("reliability", reliability)
            # print("reliability", reliability.shape)

        else:

            # Au début, toutes les instances sont fiables
            reliability = initial_reliability.to(device)

        reliability = reliability.to(device).float()

        # print("instance_labels", instance_labels.shape)
        # print("instance_labels", instance_labels)
        # print("reliability", reliability.shape)
        # print("instance_labels", reliability)
        # print("batch[bag_labels", batch["bag_labels"].shape)
        # for reliability_val, instance, label in zip(reliability, instance_labels, batch["bag_labels"]):
        #     print(
        #         f"Reliability: {reliability_val.item():.4f} | "
        #         f"Instance label: {instance.item():.4f} | "
        #         f"Bag label: {label.item()}"
        #     )

        # --------------------------------------------------
        # 3. Forward avec le modèle courant
        # --------------------------------------------------

        # all_logits = []

        optimizer.zero_grad()

        # for micro_images in split_micro_batches(
        #     images,
        #     micro_batch_size=40
        # ):

        logits = model(
            images,
            return_features=False,
        ).reshape(-1)

        #     all_logits.append(micro_logits)

        # # Reconstruire les logits dans l'ordre initial

        # logits = torch.cat(all_logits, dim=0)

        # print_mps_memory()

        # print("logits", logits.shape)
        # print("logits", instance_labels.shape)
        # print("reliability", reliability.shape)

        # image [4, 3, 224, 224]
        # model(images).shape [4, 1]
        # logits.shape [4]

        # --------------------------------------------------
        # 4. Loss UD-MIL
        # --------------------------------------------------

        loss_dict = udmil_loss(
            logits=logits,
            instance_labels=instance_labels,
            reliability=reliability,
            classifier_weights=[model.classifier.weight],
            total_instances=total_instances,
        )

        loss = loss_dict["loss"]

        # --------------------------------------------------
        # 5. Optimisation
        # --------------------------------------------------

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        # print_mps_memory()

        train_dataloader.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return total_loss / len(train_dataloader)



def val_one_epoch(
    val_dataloader,
    model,
    device,
    reliability_manager,
    checkpoints,
    total_instances,
    threshold = 0.5,
    
):
    model.eval()

    model.backbone.eval()
    model.projection.eval()
    model.classifier.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in val_dataloader:

            images = batch["images"].to(device)
            # 4 -> [0,0,1,1]
            bag_labels = batch["bag_labels"].to(device)
            # 40 -> [0,0,0,0,1,1,1,2,2,2,3,3,3]
            bag_ids = batch["bag_ids"].to(device)

            instance_labels, initial_reliability = (
                reliability_manager.initialization_reliability(batch)
            )

            instance_labels = instance_labels.to(device).float()

            # --------------------------------------------------
            # 2. Mise à jour de Reliability R
            # --------------------------------------------------

            # On ne peux avoir 0 ou un seul checkpoint
            if len(checkpoints) >= 2:

                p_M = get_ensemble_predictions(
                    model=model,
                    checkpoints=checkpoints,
                    images=images,
                    device=device,
                )

                reliability = reliability_manager.update_reliability(
                    batch=batch,
                    p_M=p_M,
                )

            else:

                # Au début, toutes les instances sont fiables
                reliability = initial_reliability.to(device)

            reliability = reliability.to(device).float()

            # all_logits = []

            # for micro_images in split_micro_batches(
            #     images,
            #     micro_batch_size=40
            # ):
    
            logits = model(
                images,
                return_features=False
            ).reshape(-1)
    
            #     all_logits.append(micro_logits)
    
            # # Reconstruire les logits dans l'ordre initial
    
            # logits = torch.cat(all_logits, dim=0)

            loss_dict = udmil_loss(
                logits=logits,
                instance_labels=instance_labels,
                reliability=reliability,
                classifier_weights=[model.classifier.weight],
                total_instances=total_instances,
            )

            
            loss = loss_dict["loss"]
            total_loss += loss.item()

            # print("logits", logits)
            # print("logits.shape", logits.shape)

            probabilities = torch.sigmoid(logits)
                

            # print("probabilities", logits)
            # print("probabilities.shape", logits.shape)

            # Agrégation des prédictions par volume
            n_bags = len(bag_labels)

            # Initialiser bag à 4 bags à 0
            bag_probabilities = torch.zeros(
                n_bags,
                device=device
            )
            # print("bag_probabilities", bag_probabilities)

            # recupérer la probabilité la plus élévé parmis tous les bscans
            bag_probabilities.scatter_reduce_(
                0,
                bag_ids,
                probabilities,
                reduce="amax",
                include_self=False
            )
            # print("bag_probabilities", bag_probabilities)
            

            # On parle du tags ici
            predictions = (
                bag_probabilities >= threshold
            ).int()

            all_predictions.extend(
                predictions.detach().cpu().tolist()
            )

            all_labels.extend(
                bag_labels.detach().cpu().tolist()
            )

            # print("all_predictions_batch", all_predictions)
            # print("all_labels_batch", all_labels)

    f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )
    print("all_prediction_epoch", all_predictions)
    print("all_labels_epoch", all_labels)
    print("f1",f1)
    print("accuracy",accuracy)

    return f1, accuracy, total_loss / len(val_dataloader)

def udmil_training_all(
    train_loader,
    val_loader,
    device,
    epochs,
    early_stopping,
    model,
    reliability_managers,
    total_instances_train,
    total_instances_val,
    learning_rate,
    checkpoint_dir,
    run,
):
    iteration = 1

    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(
        checkpoint_dir,
        f"udmil_best_ite{iteration}.pth"
    )

    for param in model.parameters():
        param.requires_grad = False

    for block in model.backbone.blocks[-8:]:
        for param in block.parameters():
            param.requires_grad = True

    # for layer in [model.backbone.layer3, model.backbone.layer4]:
    #     for param in layer.parameters():
    #         param.requires_grad = True

    for param in model.backbone.fc_norm.parameters():
        param.requires_grad = True

    # for param in model.backbone.parameters():
    #     param.requires_grad = False
    # for param in model.backbone.parameters():
    #     param.requires_grad = True

    for param in model.projection.parameters():
        param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True

    # Voir le spoids qui sont entraînés
    for name, param in model.named_parameters():
        print(
            name,
            param.requires_grad
        )

    # learning_rate1 = 1e-5

    optimizer = torch.optim.AdamW([
        {
            "params": model.backbone.blocks[-8:].parameters(),
            "lr": learning_rate,
            "weight_decay": 0.05,
        },
        # {
        #     "params": list(model.backbone.layer3.parameters()) +
        #             list(model.backbone.layer4.parameters()),
        #     "lr": learning_rate
        # },
         {
            "params": model.backbone.fc_norm.parameters(),
            "lr": learning_rate,
            "weight_decay": 0.01,
        },
        # {
        #     "params": model.backbone.parameters(),
        #     "lr": learning_rate,
        #     "weight_decay": 1e-4
        # },
        {
            "params": model.projection.parameters(),
            "lr": learning_rate,
            "weight_decay": 1e-4
        },
        {
            "params": model.classifier.parameters(),
            "lr": learning_rate,
            "weight_decay": 0

        }

    ])

    best_val_f1 = float("-inf")
    best_val_acc = float("-inf")
    best_val_loss = float("+inf")
    patience_counter = 0

    epoch_checkpoints = []
    checkpoints = []
    val_scores = []
    val_f1_score = []
    val_accuracy = []
    liste_train_loss = []
    liste_val_loss = []

    for epoch in range(epochs):

        # -------------------------
        # Training
        # -------------------------

        train_bar = tqdm(
            train_loader,
            desc=f"Train {epoch + 1}/{epochs}"
        )

        train_loss = train_one_epoch(
            train_dataloader=train_bar,
            model=model,
            device=device,
            optimizer=optimizer,
            reliability_manager=reliability_managers,
            checkpoints=checkpoints,
            total_instances=total_instances_train,
        )

        liste_train_loss.append(train_loss)

        # -------------------------
        # Validation
        # -------------------------

        val_bar = tqdm(
            val_loader,
            desc=f"Val {epoch + 1}/{epochs}"
        )

        val_f1, val_acc, val_loss = val_one_epoch(
            val_bar,
            model,
            device,
            reliability_managers,
            checkpoints,
            total_instances_val,
            threshold = 0.5,
        )
        
        print(
            f"| Epoch {epoch + 1}/{epochs} "
            f"| Train loss: {train_loss:.4f} "
            f"|Val F1: {val_f1:.6f}"
            f"|Val Acc : {val_acc:.6f}"
            f"|Val loss : {val_loss:.6f}"
        )


        run.log({
            "Epoch" : epoch + 1,
            "Train loss" : train_loss,
            "Val loss": val_loss,
            "Val F1": val_f1,
            "Val Acc": val_acc
        })

        val_scores.append(val_f1)
        val_f1_score.append(val_f1)
        val_accuracy.append(val_acc)
        liste_val_loss.append(val_loss)


        # -------------------------
        # Best checkpoint
        # -------------------------

        in_phase_1 = len(checkpoints) < 2

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            patience_counter = 0
            best_epoch_save = epoch +1

            torch.save(
                model.state_dict(),
                checkpoint_path
            )
            print(f"saved model {iteration}")

        elif not in_phase_1:
            patience_counter += 1


        # Best val_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        # Best val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        
        # --------------------------------------
        # ADD CHECKPOINT TO ENSEMBLE
        # --------------------------------------

        checkpoint = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

        epoch_checkpoints.append(checkpoint)

        # Garder uniquement les M (5) derniers checkpoints
        # checkpoints = checkpoints[-ensemble_size:]

        if (epoch + 1) % 12 == 0:

            recent_scores = val_scores[-12:]
            recent_checkpoints = epoch_checkpoints[-12:]

            best_epoch = max(range(12), key=lambda i: recent_scores[i])

            # Récupérer l'indice de val_score maximum
            top_k = 3

            best_indices = sorted(
                range(len(recent_scores)),
                key=lambda i: recent_scores[i],
                reverse=True
            )[:top_k]

            # checkpoints = recent_checkpoints[start:end]
            checkpoints = [
                recent_checkpoints[i]
                for i in best_indices
            ]
            best_checkpoints = recent_checkpoints[best_epoch]

            print(
                f"Best epoch: {best_epoch + 1} | "
                f"Selected checkpoints: "
                f"Best indices {best_indices}"
                # f"{start + 1} to {end}"
            )

            #--------------------
            # Fine tuning
            # -------------------

            model.load_state_dict(best_checkpoints)

            # Préparer l'itération suivante uniquement si nécessaire
            if epoch + 1 < epochs:

                # Freeze all layers
                for param in model.parameters():
                    param.requires_grad = False

                for block in model.backbone.blocks[-8:]:
                    for param in block.parameters():
                        param.requires_grad = True

                # for layer in [model.backbone.layer3, model.backbone.layer4]:
                #     for param in layer.parameters():
                #         param.requires_grad = True

                for param in model.backbone.fc_norm.parameters():
                    param.requires_grad = True
                # for param in model.backbone.parameters():
                #     param.requires_grad = False

                # for param in model.backbone.parameters():
                #     param.requires_grad = True

                # Freeze/unfreeze projection layer
                for param in model.projection.parameters():
                    param.requires_grad = True

                # Freeze/unfreeze classification layer
                for param in model.classifier.parameters():
                    param.requires_grad = True

                # learning_rate *= 0.1
                # learning_rate1 *= 0.1
                optimizer = torch.optim.AdamW([
                    {
                        "params": model.backbone.blocks[-8:].parameters(),
                        "lr": learning_rate,
                        "weight_decay": 0.05,
                    },
                    # {
                    #     "params": list(model.backbone.layer3.parameters()) +
                    #             list(model.backbone.layer4.parameters()),
                    #     "lr": learning_rate
                    # },
                     {
                        "params": model.backbone.fc_norm.parameters(),
                        "lr": learning_rate,
                        "weight_decay": 0.01,
                    },
                    # {
                    #     "params": model.backbone.parameters(),
                    #     "lr": learning_rate,
                    #     "weight_decay": 1e-4
                    # },
                    {
                        "params": model.projection.parameters(),
                        "lr": learning_rate,
                        "weight_decay": 1e-4
                    },
                    {
                        "params": model.classifier.parameters(),
                        "lr": learning_rate,
                        "weight_decay": 0
                    }

                ])

                # Clear checkpoints for next block
                epoch_checkpoints = []
                val_scores = []
                patience_counter = 0

                iteration += 1

                best_val_f1 = float("-inf")

                checkpoint_path = os.path.join(
                    checkpoint_dir,
                    f"udmil_best_ite{iteration}.pth"
                )
            
            # best_val_f1 = float("-inf")

            # -------------------------
            # Early stopping
            # -------------------------

        if patience_counter >= early_stopping:

            print(
                f"Early stopping"
                f"at epoch {epoch + 1}"
            )

            break

        # -------------------------
        # Load best checkpoint
        # -------------------------

    # model.load_state_dict(
    #     torch.load(
    #         checkpoint_path,
    #         map_location=device,
    #         weights_only=True,
    #     )
    # )

    run.log({
        "best_val_F1" : best_val_f1,
        "best_val_Acc": best_val_acc,
        "best_val_loss": best_val_loss
    })

    best_weights = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Création d'un artifact W&B
    artifact = wandb.Artifact(
        name="udmil-best-model",
        type="model"
    )

    artifact.add_file(checkpoint_path)

    # Envoi vers W&B
    run.log_artifact(artifact)

    print("epoch model save", best_epoch_save)

    # model.load_state_dict(best_weights)

    # best_weights = model

    return best_weights, liste_train_loss, liste_val_loss, val_f1_score, val_accuracy



    

        
        