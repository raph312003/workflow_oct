import torch
import torch.nn.functional as F


import torch
import torch.nn.functional as F


def udmil_loss(
    logits,
    instance_labels,
    reliability,
    classifier_weights,
    total_instances,
):

    logits = logits.reshape(-1)
    instance_labels = instance_labels.float().reshape(-1)
    reliability = reliability.float().reshape(-1)

    # print("logits", logits)
    # print("instance_labels", instance_labels)
    # print("reliability", reliability)

    # BCE individuelle de chaque B-scan
    # print("logits", logits)
    # print("instance_labels", instance_labels)

    # Sigmoid intégré
    # bce -> calculer l'erreur de prédiction
    bce = F.binary_cross_entropy_with_logits(
        logits,
        instance_labels,
        reduction="none",
    )

    # BCE pondérée par la fiabilité batchsize
    # classification_loss = (
    #     (reliability * bce).sum()
    #     / total_instances
    # )

    # Diviser par le nombre d'instance fiable 
    # print("reliability", reliability)
    # print("reliability.shape", reliability.shape)
    # print("bce", bce)
    # print("bce.shape", bce.shape)
    classification_loss = (
        (reliability * bce).sum()
        / reliability.sum().clamp_min(1.0)
    )

    # Regularisation L2 du classifieur
    # l2_regularization = 0.5 * sum(
    #     param.pow(2).sum()
    #     for param in classifier_weights
    # )

    # l2_norm = sum(
    #     param.pow(2).sum()
    #     for param in classifier_weights
    # )

    # print("Norme L2 au carré :", l2_norm.item())
    # print("Norme L2 :", l2_norm.sqrt().item())

    # Loss finale
    total_loss = (
        classification_loss
        # + l2_regularization
    )

    # print(
    #     f"Classification: {classification_loss.item():.6f} | "
    #     f"L2: {l2_regularization.item():.6f} | "
    #     f"Total: {total_loss.item():.6f}"
    # )

    return {
        "loss": total_loss,
        "classification_loss": classification_loss,
    }