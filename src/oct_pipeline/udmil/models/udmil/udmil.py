
import numpy as np


import torch


class ReliabilityManager:

    def __init__(self, tau=0.5):
        self.tau = tau

    def initialization_reliability(self, batch):

        bag_labels = batch["bag_labels"]
        bag_ids = batch["bag_ids"]

        # bag_ids = torch.tensor([
        #     0, 0, 0,          # Bag 0 : 3 instances
        #     1, 1, 1, 1,       # Bag 1 : 4 instances
        #     2, 2,             # Bag 2 : 2 instances
        #     3, 3, 3           # Bag 3 : 3 instances
        # ])

        # Récupérer le label du bag auquel appartient chaque instance
        # instance_labels = torch.tensor([
            # 0, 0, 0,          # Bag 0
            # 1, 1, 1, 1,       # Bag 1
            # 1, 1,             # Bag 2
            # 0, 0, 0           # Bag 3
            # ])
        instance_labels = bag_labels[bag_ids].long()

        reliability = torch.ones(
            len(instance_labels),
            dtype=torch.float32
        )

        # reliability = torch.tensor([
        #     1, 1, 1,
        #     1, 1, 1, 1,
        #     1, 1,
        #     1, 1, 1
        # ])

        return instance_labels, reliability

    @torch.no_grad()
    def update_reliability(self, batch, p_M):

        bag_labels = batch["bag_labels"]
        bag_ids = batch["bag_ids"]

        # Calculer la moyenne et ecart type des probas de chaque instance en fonction des différents models M=5
        mu = p_M.mean(dim=0)

        sigma = p_M.std(
            dim=0,
            unbiased=False
        )

        # Créer tensor reliability en fonction du nombre de logits
        reliability = torch.ones(
            len(mu),
            device=mu.device,
            dtype=torch.float32
        )

        for bag_idx in range(len(bag_labels)):

            # Bags négatifs : toutes les instances restent fiables
            if bag_labels[bag_idx] == 0:
                # tous les instances d'un labels négatives sont mises à 0
                continue

            mask = bag_ids == bag_idx

            indices = torch.where(mask)[0]
            # récupérer les indices des instances

            # récupérer la moyenne et ecart type d'un bag en focntion des isntances
            mu_t = mu[indices]
            sigma_t = sigma[indices]

            gamma_t = sigma_t.mean()

            # Pour chaque instance du bag soit 1 (TRUE) soit 0 (FALSE)
            reliable_mask = (
                (mu_t > self.tau)
                &
                (sigma_t < gamma_t)
            )

            # print("reliable_mask", reliable_mask)

            # Ajouter 0 ou 1 pour les instances avec un bag positif
            reliability[indices] = reliable_mask.float()
            

            # Au moins une instance doit être sélectionnée
            # Sélectionner l'instance avec la plus grande moyenne
            # Si la somme de tous les instances du bags sont égals à 0 alors il faut en mettre une a 1
            if reliable_mask.sum() == 0:

                reliability[indices] = 0

                best_idx = torch.argmax(mu_t)

                reliability[indices[best_idx]] = 1

        return reliability
        # Pondéré les instances de contribution dans la loss



import torch


@torch.no_grad()
def get_ensemble_predictions(
    model,
    checkpoints,
    images,
    device,
):

    was_training = model.training
    # True -> model.train()
    # false -> model.val()

    all_predictions = []

    # Sauvegarder les poids du modèle de base dans un dictionnaire
    current_state = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
    }

    try:
        # code à exécuter
        model.eval()

        for checkpoint in checkpoints:

            model.load_state_dict(checkpoint)

            logits = model(images).reshape(-1)

            probabilities = torch.sigmoid(logits)

            all_predictions.append(probabilities)

        # [M, N]
        p_M = torch.stack(all_predictions, dim=0)

    finally :
        # code à exécuter dans tous les cas

        # Restaurer les poids actuels du modèle
        model.load_state_dict(current_state)

        # récupérer l'état initial
        model.train(was_training)

    return p_M




        


            


    

        