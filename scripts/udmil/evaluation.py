from src.oct_pipeline.udmil.data.load_data import OCTDataset, collate_bags
from src.oct_pipeline.loading import intranet_connect
from src.oct_pipeline.param import parameters_info

from src.oct_pipeline.udmil.models.udmil.model import OCT_RNN_Model, GradCAMWrapper, UDMILGradCAMWrapper, UDMILRNNGradCAMWrapper # InstanceClassifier, RESnet18, RNN_classifier
from src.oct_pipeline.udmil.models.udmil.resnet import InstanceClassifier, RESnet18, RNN_classifier
from src.oct_pipeline.udmil.models.udmil.retfound import RETFound_mae, interpolate_pos_embed
from src.oct_pipeline.udmil.trainings.test_udmil import udmil_testing_all

import yaml
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
import wandb
import os

from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
# from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image

from collections import OrderedDict

def adapt_rnn_state_dict(state_dict):
    new_state_dict = OrderedDict()

    for key, value in state_dict.items():

        if key.startswith("rnn.lstm."):
            key = key.replace(
                "rnn.lstm.",
                "rnn.lstm.lstm.",
                1
            )

        new_state_dict[key] = value

    return new_state_dict

class BinaryClassifierOutputTarget:
    def __init__(self, category):
        self.category = category

    def __call__(self, model_output):
        if self.category == 1:
            return model_output.squeeze()

        return -model_output.squeeze()

def reshape_transform_vit(tensor):

    # print("Before:", tensor.shape)

    # Suppression du token CLS
    tensor = tensor[:, 1:, :]

    B, N, D = tensor.shape

    assert N == 196, f"Unexpected number of tokens: {N}"
    # assert N == 160, f"Unexpected number of tokens: {N}"

    # Reconstruction de la grille spatiale
    # tensor = tensor.reshape(B, 10, 16, D)
    tensor = tensor.reshape(B, 14, 14, D)

    # [B, D, H, W] -> B, 10, 16, 1024
    tensor = tensor.permute(0, 3, 1, 2)

    # print("After:", tensor.shape)

    return tensor

# Réseau produit un logit en sortie
# y=1 sigma(logit)
# y=0 -sigma(logit)

def main():
    # args = setup_argparse()
    parser = argparse.ArgumentParser(description="Extract dataset in csv file")
    parser.add_argument("--config", default="configs/udmil/evaluation.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    wandb_config = config["wandb"]
    if wandb_config["enabled"]:
        run = wandb.init(
            project=wandb_config["projet"],
            job_type="evaluation"

        )
        
    client = intranet_connect(config["username"], config["password"], config["url"])
    #transform = build_transform(is_train, args)

    inv = pd.read_csv(config["dataset"])

    patient_data_opt_test = inv[inv["split"] == "val"]#.reset(drop=True)

    resnet = config["resnet"]
    retfound = config["retfound"]

    if resnet["enabled"]:
        backbone = RESnet18()
        size = resnet["size"]
        output_backbone_feature = resnet["output_backbone_feature"]
        name_arch = "resnet"

        reshape_transform=None
    
    if retfound["enabled"]:
        backbone = RETFound_mae(
            # inverser width, height -> height, width
            # img_size = retfound["size"][::-1],
            img_size = retfound["size"],
            in_chans = retfound["in_chans"],
            global_pool = retfound["global_pool"]
        )
        size = retfound["size"]
        output_backbone_feature = retfound["output_backbone_feature"]
        name_udmil = retfound["name"]
        name_arch = "retfound"

        reshape_transform=reshape_transform_vit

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

    dataset_test = OCTDataset(
        df=patient_data_opt_test,
        client=client,
        size = size
    )

    subset_test = Subset(
        dataset_test,
        range(len(dataset_test))
        # range(min(10,len(dataset_test)))
    )
    print("len(subset_test)",len(subset_test))

    test_loader = DataLoader(
        subset_test,
        config["batch_size"],
        shuffle=True,
        collate_fn=collate_bags
    )

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(
        "mps" if torch.backends.mps.is_available() 
        else "cuda" if torch.cuda.is_available() 
        else "cpu"
    )

    print(f"Running device on {device}")
    
    model_udmil = InstanceClassifier(
        backbone=backbone,
        output_backbone_feature=output_backbone_feature,
        feature_dim=config["mlp_feature"],
        arch=name_arch
    ).to(device)

    model_rnn = RNN_classifier(
        feature_dim=config["feature_dim"],
        hidden_dim=config["hidden_dim"],
        fc_hidden_dim=config["fc_hidden_dim"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    )

    # Load .pth avec wandb ou pas
    if wandb_config["enabled"]:
        artifact= run.use_artifact(
            wandb_config["udmil_model"],
            type="model"
        )
        artifact_dir = artifact.download()

        # checkpoint_path = os.path.join(artifact_dir, "udmil_best.pth")
        checkpoint_path = os.path.join(artifact_dir, "udmil_best_ite3.pth")
    else :
        checkpoint_path = config["checkpoint_udmil"]

    best_weights_udmil = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model_udmil.load_state_dict(best_weights_udmil)
    # parameters_info(model_udmil)

    # Combiner les modeles pour récupérer les features de 
    combine_model = OCT_RNN_Model(
        udmil=model_udmil,
        rnn=model_rnn,
        state=config["state"],
        target_layer = config["target_layer"],
        target_class = config["target_class"]
    ).to(device)

    # Load .pth avec wandb ou pas
    if wandb_config["enabled"]:
        artifact= run.use_artifact(
            wandb_config["rnn_model"],
            type="model"
        )
        artifact_dir = artifact.download()

        checkpoint_path = os.path.join(artifact_dir, "RNN_best.pth")
    else :
        checkpoint_path = config["checkpoint_rnn"]

    best_weights_RNN = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # Changer le nom des poids
    # best_weights_RNN = adapt_rnn_state_dict(best_weights_RNN)

    combine_model.load_state_dict(best_weights_RNN)

    # for p in combine_model.parameters():
    #     p.requires_grad_(False)

    # if config["gradcam"] == "combine_model":
    cam_model_0 = UDMILRNNGradCAMWrapper(combine_model, name_arch)

    # if config["gradcam"] == "udmil":
    cam_model_1 = UDMILGradCAMWrapper(model_udmil)


    if retfound["enabled"]:
        target_layers = [
            combine_model.udmil.backbone.blocks[-1].norm1
        ]
        # target_layers = [
        #     retfound.blocks[-1].norm2
        # ]

    # -1 pour dernier basicBlocks
    if resnet["enabled"]:
        layer_name = config["target_layer"]

        target_layers = [
            getattr(combine_model.udmil.backbone, layer_name)[-1].conv1
        ]

    cam_0 = GradCAM(
        model = cam_model_0, # Architecture complet
        target_layers = target_layers, # layer à analyser
        reshape_transform=reshape_transform # transformation spécifique activation
    ) 
    cam_1 = GradCAM(
        model = cam_model_1, # Architecture complet
        target_layers = target_layers, # layer à analyser
        reshape_transform=reshape_transform # transformation spécifique activation
    ) # choose class index

    f1_rnn, accuracy_rnn, f1_udmil, accuracy_udmil = udmil_testing_all(
        test_loader,
        cam_1,
        cam_model_1,
        cam_0,
        cam_model_0,
        device,
        combine_model,
        config["display_dir"],
        best_weights_RNN,
        name_arch,
        threshold=0.5
    )

    print("f1_score_rnn", f1_rnn)
    print("accuracy_rnn", accuracy_rnn)
    print("f1_score_udmil", f1_udmil)
    print("accuracy_udmil", accuracy_udmil)

if __name__ == "__main__":
    main()