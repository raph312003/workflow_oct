from src.oct_pipeline.udmil.data.load_data import OCTDataset, collate_bags
from src.oct_pipeline.loading import intranet_connect

from src.oct_pipeline.udmil.models.udmil.model import InstanceClassifier, RESnet50, OCT_RNN_Model, RNN_classifier
from src.oct_pipeline.udmil.models.udmil.retfound import RETFound_mae, VisionTransformer, interpolate_pos_embed
from src.oct_pipeline.udmil.trainings.train_rnn import RNN_trainer_all
from src.oct_pipeline.udmil.trainings.train_udmil import udmil_training_all
from src.oct_pipeline.udmil.models.udmil.udmil import ReliabilityManager
from src.oct_pipeline.display import display_train_val_loss, display_train_val_F1_score

import yaml
import argparse
import pandas as pd
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.oct_pipeline.loading import show_oct

import torch
from torch.utils.data import DataLoader, Subset
import yaml
import wandb

def init_wandb(config, model_name, project):

    run = wandb.init(
        project=project,
        name=model_name,
        config=config,
        reinit="finish_previous"
    )

    return run

def main():
    # args = setup_argparse()
    parser = argparse.ArgumentParser(description="Extract dataset in csv file")
    parser.add_argument("--config", default="configs/udmil/train.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    client = intranet_connect(config["username"], config["password"], config["url"])
    #transform = build_transform(is_train, args)

    inv = pd.read_csv(config["dataset"])

    patient_data_opt_train = inv[inv["split"] == "train"]#.reset(drop=True)
    patient_data_opt_val = inv[inv["split"] == "val"]#.reset(drop=True)

    data_augmentation = config["data_augmentation"]

    resnet = config["resnet"]
    retfound = config["retfound"]

    if data_augmentation["enabled"]:

        train_transform = A.Compose(
            [  
                A.Rotate(limit=5, p=1.0),
                # Scaling : facteur entre 0.9 et 1.1
                A.Affine(
                    scale=(0.9, 1.1),
                    translate_percent=(-0.05, 0.05),
                    p=0.5,
                ),
                # Brightness +- 10%, contrast +- 10%
                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                    p=0.5,
                ),
                A.Normalize(
                    mean=[0.0, 0.0, 0.0],
                    std=[1.0, 1.0, 1.0],
                    max_pixel_value=255.0,
                ),
                ToTensorV2(),        
            ],
        )

    else :
        train_transform = None

    if resnet["enabled"]:
        backbone = RESnet50()
        size = resnet["size"]
        output_backbone_feature = resnet["output_backbone_feature"]
        name_udmil = resnet["name"]

    if retfound["enabled"]:
        backbone = RETFound_mae(
            # inverser width, height -> height, width
            img_size = retfound["size"][::-1],
            in_chans = retfound["in_chans"]
        )
        size = retfound["size"]
        output_backbone_feature = retfound["output_backbone_feature"]
        name_udmil = retfound["name"]

        checkpoint = torch.load(
            retfound["path_retfound"],
            map_location="cpu",
            weights_only=False
        )

        state_dict = checkpoint["model"]

        # Supprimer les têtes du décodeur MAE du checkpoint
        state_dict.pop("head.weight", None)
        state_dict.pop("head.bias", None)

        # Supprimer les poids du décodeur MAE
        encoder_weights = {
            k: v
            for k, v in state_dict.items()
            if not k.startswith((
                "mask_token",
                "decoder_"
            ))
        }

        encoder_weights = interpolate_pos_embed(
            encoder_weights, 
            backbone
        )

        backbone.load_state_dict(
            encoder_weights,
            strict=False
        )

    dataset_train = OCTDataset(
        df=patient_data_opt_train,
        client=client,
        size = size,
        transform = train_transform
    )

    dataset_val = OCTDataset(
        df=patient_data_opt_val,
        client=client,
        size = size,
        transform = train_transform
    )

    dataset_train_test = Subset(
        dataset_train,
        range(len(dataset_train))
    )

    dataset_val_test = Subset(
        dataset_val,
        range(len(dataset_val))
    )

    train_loader = DataLoader(
        dataset_train_test,
        config["batch_size"],
        shuffle=True,
        collate_fn=collate_bags
    )

    val_loader = DataLoader(
        dataset_val_test,
        config["batch_size"],
        shuffle=False,
        collate_fn=collate_bags
    )

    # train_dataiter = iter(train_loader)
    # scans_train = next(train_dataiter)
    # print(type(scans_train))
    # print(scans_train["images"].shape)
    # print(scans_train["bag_labels"].shape)
    # print(scans_train["bag_ids"].shape)
    # print(scans_train["scan_indices"].shape)
    # print(len(scans_train["patient_ids"]))
    # print(len(scans_train["volume_ids"]))
    # print(len(scans_train["pixel_spacing"]))
    

    # val_dataiter = iter(val_loader)
    # scans_val = next(val_dataiter)
    # print(type(scans_val))
    # print(scans_val["images"].shape)
    # print(scans_val["bag_labels"].shape)
    # print(scans_val["bag_ids"].shape)
    # print(scans_val["scan_indices"].shape)
    # print(len(scans_val["patient_ids"]))
    # print(len(scans_val["volume_ids"]))
    # print(len(scans_val["pixel_spacing"]))

    # ---- show bscans ----
    # for idx in range(scans_val["bag_labels"].shape[0]):
    #     # Sélectionner les B-scans du bag idx
    #     indice = scans_val["bag_ids"] == idx

    #     # Récupérer les images correspondantes
    #     cube = scans_val["images"][indice]

    #     ps = scans_val["pixel_spacing"][idx]
    #     id_p = scans_val["patient_ids"][idx]
    #     id_v = scans_val["volume_ids"][idx]
    #     print("id", id)

    #     print(cube.shape)
    #     show_oct(cube[:,0,:,:].numpy(), "images", id_p, id_v, ps)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(
        "mps" if torch.backends.mps.is_available() 
        else "cuda" if torch.cuda.is_available() 
        else "cpu"
    )

    print(f"Running device on {device}")

    udmil = config["model_udmil"]
    rnn = config["model_rnn"]

    # ----------
    # udml
    # ----------

    # Manager propre au modèle récuperer objet
    reliability_managers = ReliabilityManager(udmil["tau"])

    # Nombre total d'instances propre au dataset
    total_instances_train = sum(
        len(sample["images"])
        for sample in train_loader.dataset
    )
    total_instances_val = sum(
        len(sample["images"])
        for sample in val_loader.dataset
    )
    # print("total_instances", total_instances_train)

    model_udmil = InstanceClassifier(
        backbone=backbone,
        output_backbone_feature=output_backbone_feature,
        feature_dim=udmil["feature_dim"]
    ).to(device)

    run_udmil = init_wandb(config, name_udmil, config["project_wandb"])

    try :
        (
            best_weights_udmil, 
            best_f1_scores_udmil, 
            liste_train_loss, 
            liste_val_loss, 
            val_F1, 
            val_accuracy 
        ) = udmil_training_all(
            train_loader,
            val_loader,
            device,
            udmil["epochs"],
            udmil["early_stopping"],
            model_udmil,
            reliability_managers,
            total_instances_train,
            total_instances_val,
            udmil["lr"],
            udmil["checkpoint_dir"],
            run_udmil
        )
    finally:
        run_udmil.finish()
    # training udmil
    

    display_train_val_loss(liste_train_loss, liste_val_loss, udmil["plot_dir"])
    
    display_train_val_F1_score(val_F1, val_accuracy, udmil["plot_dir"])
    
    # ---------
    # RNN
    # ---------

    # Model RNN
    model_rnn = RNN_classifier(
        feature_dim=rnn["feature_dim"],
        hidden_dim=rnn["hidden_dim"],
        fc_hidden_dim=rnn["fc_hidden_dim"],
        num_classes=rnn["num_classes"],
        dropout=rnn["dropout"],
    )

    model_udmil.load_state_dict(best_weights_udmil)
    # model_udmil.load_state_dict(
    #     torch.load(
    #         "models/udmil/udmil_best.pth",
    #         map_location=device,
    #         weights_only=True,
    #     )
    # )

    # Combiner les modeles pour récupérer les features de 
    combine_model = OCT_RNN_Model(
        udmil=model_udmil,
        rnn=model_rnn
    ).to(device)

    run_rnn = init_wandb(config, rnn["name"], config["project_wandb"])

    # RNN_trainer_all
    try:
        best_weights_rnn, best_f1_scores_rnn, liste_train_loss, liste_val_loss = RNN_trainer_all(
            train_loader,
            val_loader,
            device,
            rnn["epochs"],
            rnn["early_stopping"],
            combine_model,
            rnn["lr"],
            rnn["checkpoint_dir"],
            run_rnn
        )
    finally :
        run_rnn.finish()

    print("----Results-----")

    # print("best_f1_scores_udmil", best_f1_scores_udmil)
    print("best_f1_scores_rnn", best_f1_scores_rnn)

    display_train_val_loss(liste_train_loss, liste_val_loss, rnn["plot_dir"])



if __name__ == "__main__":
    main()