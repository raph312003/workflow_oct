import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from pytorch_grad_cam.utils.image import show_cam_on_image
import torch
import cv2

from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import time
import gc

class PositiveTarget:
    def __call__(self, model_output):
        return model_output[0]

class NegativeTarget:
    def __call__(self, model_output):
        return -model_output[0]


class BinaryClassifierOutputTarget:
    def __init__(self, category):
        self.category = category

    def __call__(self, model_output):
        if self.category == 1:
            return model_output.squeeze()

        return -model_output.squeeze()

def bounding_boxs_lesions(labels, nombre_lesions):
    mask = np.zeros_like(labels, dtype=np.uint16)
    bmask = np.zeros_like(labels, dtype=np.uint8)

    for idx, i in enumerate(range(len(nombre_lesions))):
        lesion = labels == idx + 1 # 1,2,3,...

        ys, xs = np.where(lesion>0)

        if len(xs) > 0:
            x_min = xs.min()
            y_min = ys.min()
            x_max = xs.max()
            y_max = ys.max()

        cote_x = x_max - x_min +1
        cote_y = y_max - y_min +1

        ratio_x = np.random.uniform(0.10,0.50)
        ratio_y = np.random.uniform(0.10,0.50)


        ajout_x = int(cote_x*ratio_x)  # cote_x + 0-50%
        ajout_y = int(cote_y*ratio_y) # cote_y + 0-50%

        bas = np.random.randint(0, ajout_y+1)
        haut = ajout_y - bas

        gauche = np.random.randint(0, ajout_x+1)
        droite = ajout_x - gauche

        # Nouvelles coordonnées de la bounding box
        bx_min = max(0, x_min - gauche)
        by_min = max(0, y_min - haut)

        bx_max = min(lesion.shape[1], x_max + droite + 1)
        by_max = min(lesion.shape[0], y_max + bas + 1)

        # Boîte précise
        mask[y_min:y_max+1, x_min:x_max+1] = idx + 1

        # Boîte imprécise
        bmask[by_min:by_max, bx_min:bx_max] = idx + 1

        print("idx", idx + 1, "x =",bx_min,"y =",by_min, "area =",bx_max*by_max)
        
    return mask, bmask


def tensor2image(x, i=0, p=99):
    x = x[i, 0].detach().cpu().float().clamp(min=0).numpy()
    x = cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR)
    x = np.clip(x / (np.percentile(x, p) + 1e-8), 0, 1)
    return x

def print_mps_memory(label):
    torch.mps.synchronize()

    allocated = torch.mps.current_allocated_memory() / 1024**3
    driver = torch.mps.driver_allocated_memory() / 1024**3

    print(
        f"{label} | "
        f"Allocated: {allocated:.2f} GB | "
        f"Driver: {driver:.2f} GB"
    )

def select_uniform_slices(n, n_slices=5):
    """
    Sélectionne uniformément n_slices B-scans parmi n B-scans.
    Inclut toujours le premier et le dernier B-scan.
    """
    if n_slices <= 0:
        raise ValueError("n_slices doit être supérieur à 0")

    if n_slices >= n:
        return list(range(n))

    idx = np.linspace(0, n - 1, n_slices, dtype=int)

    return idx.tolist()

import gc

def clear_cam(cam):
    # libère le graphe gardé par pytorch_grad_cam
    if hasattr(cam, "outputs"):
        cam.outputs = None
    ag = cam.activations_and_grads
    ag.activations.clear()
    ag.gradients.clear()

def free_mps():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()



def show_oct_cam_retfound(
    cube,
    cam_0,
    cam_1,
    patient_dir,
    id_p,
    id_v,
    ps,
    bag_labels,
    prediction,
    bag_ids,
    scan_indices,
    instance_logits

):

    # prediction_bags = prediction.cpu().item() if torch.is_tensor(prediction) else prediction

    # n = cube.shape[0]
    

    # # Sélection uniforme de 5 B-scans
    # idx = sorted(set([
    #     0,
    #     n // 4,
    #     n // 2,
    #     3 * n // 4,
    #     n - 1
    # ]))

    asp = (ps[0] / ps[1]) if ps else "auto"

    prediction_bags = (
        prediction.cpu().item()
        if torch.is_tensor(prediction)
        else int(prediction)
    )

    n = cube.shape[0]

    # Prédictions UD-MIL sur TOUTES les B-scans
    all_instance_probabilities = torch.sigmoid(instance_logits.reshape(-1))

    all_instance_preds = (
        all_instance_probabilities >= 0.5
    ).int()

    # Règle OR sur toutes les instances
    prediction_volume = int(torch.any(all_instance_preds == 1).item())

    print(
        "Patient_id", id_p,
        "prediction_volume_instance", prediction_volume
    )

    # Sélection uniquement pour la visualisation
    # idx = sorted(set([
    #     0,
    #     n // 3,
    #     2 * n // 3,
    #     n - 1
    # ]))

    idx = select_uniform_slices(n, n_slices=10)

    instance_preds = all_instance_preds[idx].cpu().tolist()

    with torch.enable_grad():

        # Sélection des B-scans
        selected_cube = cube[idx]

        # Targets correspondant aux prédictions de chaque B-scan
        targets_instance = [
            PositiveTarget() if pred == 1 else NegativeTarget()
            for pred in instance_preds
        ]

        # Grad-CAM instance en un seul appel
        grayscale_cams_instance = cam_1(
            input_tensor=selected_cube,
            targets=targets_instance
        )
        print("Patient_id", id_p, "prediction_instance", instance_preds)

        clear_cam(cam_1)

        # # Grad-CAM bag : calcul sur le volume complet
        # target_bag = [
        #     ClassifierOutputTarget(int(prediction_bags))
        # ]

        # grayscale_cams_bag = cam_0(
        #     input_tensor=cube,
        #     targets=target_bag
        # )

        # clear_cam(cam_0)

        free_mps()


    
    fig, axes = plt.subplots(
        len(idx),
        4,#5 6
        figsize=(18, 4 * len(idx))
    )

    if len(idx) == 1:
        axes = axes[np.newaxis, :]

    for row, i_n in enumerate(idx):

        # Image OCT
        bscan = cube[i_n, 0].detach().cpu().numpy()

        # CAM correspondante
        # cam_bag = grayscale_cams_bag[i_n]
        cam_instance = grayscale_cams_instance[row]

        pred_i = instance_preds[row]

        # Seuils pour les masques
        threshold = 0.7

        # mask_0 = (cam_0 >= threshold).astype(np.uint8)
        # mask_1 = (cam_1 >= threshold).astype(np.uint8)
        mask = (cam_instance >= threshold).astype(np.uint8)

        # Original
        axes[row, 0].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 0].set_title(f"OCT - B-scan {i_n}")
        axes[row, 0].axis("off")

        # Grad-CAM Target 0
        axes[row, 1].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 1].imshow(
            cam_instance,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 1].set_title(f"Grad-CAM, instance pred {pred_i}")
        axes[row, 1].axis("off")

        # axes[row, 2].imshow(
        #     bscan,
        #     cmap="gray",
        #     aspect=asp
        # )
        # axes[row, 2].imshow(
        #     cam_bag,
        #     cmap="jet",
            
        #     alpha=0.5,
        #     vmin=0,
        #     vmax=1,
        #     aspect=asp
        # )
        # axes[row, 2].set_title(f"Grad-CAM, bag pred {prediction_bags}")
        axes[row, 2].axis("off")

        # Masque Target 0
        axes[row, 3].imshow(
            mask,
            cmap="gray",
            aspect=asp
        )
        axes[row, 3].set_title(f"bags pred={prediction_bags}, target={bag_labels}")
        axes[row, 3].axis("off")

    fig.suptitle(
        f"OPT - Patient {id_p} - Visit {id_v}\n"
        f"Shape={cube.shape} | "
        f"Label={bag_labels} | "
        f"Prediction={prediction_bags} | "
        f"Spacing={ps}"
    )

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            patient_dir,
            f"OPT_cam_{id_p}_{id_v}_label_{bag_labels}_pred_{prediction_bags}.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return prediction_volume, prediction_bags

def show_oct_cam_resnet(
    cube,
    cam_0,
    cam_1,
    patient_dir,
    id_p,
    id_v,
    ps,
    bag_labels,
    prediction,
    bag_ids,
    scan_indices,
    rcam_bag,
    rcam_instance,
    instance_logits
):

    prediction_bags = prediction.cpu().item() if torch.is_tensor(prediction) else prediction
    

    n = cube.shape[0]

    # Sélection uniforme de 5 B-scans
    idx = select_uniform_slices(n, n_slices=15)
    # idx = sorted(set([
    #     0,
    #     n // 4,
    #     n // 2,
    #     3 * n // 4,
    #     n - 1
    # ]))

    asp = (ps[0] / ps[1]) if ps else "auto"

    grayscale_cams_instance = []
    grayscale_cams_bag = []
    instance_preds = []          # prédictions par B-scan

    with torch.enable_grad():

        # ---- Instances -----
        for i in range(cube.shape[0]):

            # prediction pour chaque instance
            logits_instance = instance_logits[i]
            # sigmoid
            instance_probabilities = torch.sigmoid(logits_instance)
            # 0 ou 1

            prediction_instance = (
                instance_probabilities >= 0.5
            ).int()

            pred_i = int(prediction_instance.item())
            instance_preds.append(pred_i)

            print("Patient_id", id_p, "prediction_instance", prediction_instance.cpu().item() )

            bscan = cube[i:i+1]

            if prediction_instance == 1:
                target = [PositiveTarget()]
            else:
                target = [NegativeTarget()]

            grayscale_cam_1 = cam_1(
                input_tensor=bscan,
                targets=target
            )[0]

            grayscale_cams_instance.append(grayscale_cam_1)

        # Volume prediciton avec Udmil 
        # Si une instance =1 alors volume =1 
        prediction_volume = 1 if any(pred == 1 for pred in instance_preds) else 0
        print("Patient_id", id_p, "prediction_volume_instance", prediction_volume)
        
        # ---- Bags -----

        target_bag = [
            ClassifierOutputTarget(int(prediction_bags))
        ]

        # cube = cube.detach().clone().requires_grad_(True)
        print("Patient_id", id_p, "prediction_bags", prediction_bags)

        grayscale_cams_bag = cam_0(
            input_tensor=cube,
            targets=target_bag
        )

    # grayscale_cams_bag = np.stack(grayscale_cams_bag)
    grayscale_cams_instance = np.stack(grayscale_cams_instance)


    
    fig, axes = plt.subplots(
        len(idx),
        6,#5 6
        figsize=(18, 4 * len(idx))
    )

    if len(idx) == 1:
        axes = axes[np.newaxis, :]

    for row, i_n in enumerate(idx):

        # Image OCT
        bscan = cube[i_n, 0].detach().cpu().numpy()

        # CAM correspondante
        cam_bag = grayscale_cams_bag[i_n]
        cam_instance = grayscale_cams_instance[i_n]
        # print(cam)
        rcam_bag_img = tensor2image(rcam_bag, i_n)
        rcam_instance_img = tensor2image(rcam_instance, i_n)

        pred_i = instance_preds[i_n]

        # Seuils pour les masques
        threshold = 0.8

        # mask_0 = (cam_0 >= threshold).astype(np.uint8)
        # mask_1 = (cam_1 >= threshold).astype(np.uint8)
        mask = (rcam_instance_img >= threshold).astype(np.uint8)

        # Original
        axes[row, 0].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 0].set_title(f"OCT - B-scan {i_n}")
        axes[row, 0].axis("off")

        # Grad-CAM Target 0
        axes[row, 1].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 1].imshow(
            cam_instance,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 1].set_title(f"Grad-CAM, instance pred {pred_i}")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 2].imshow(
            rcam_instance_img,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 2].set_title(f"Relevant CAM, instance pred {pred_i} ")
        axes[row, 2].axis("off")

        axes[row, 3].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 3].imshow(
            cam_bag,
            cmap="jet",
            
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 3].set_title(f"Grad-CAM, bag pred {prediction_bags}")
        axes[row, 3].axis("off")

        axes[row, 4].imshow(
            bscan,
            cmap="gray",
            aspect=asp
        )
        axes[row, 4].imshow(
            rcam_bag_img,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 4].set_title(f"Relevant CAM, bag pred {prediction_bags} ")
        axes[row, 4].axis("off")

        # Masque Target 0
        axes[row, 5].imshow(
            mask,
            cmap="gray",
            aspect=asp
        )
        axes[row, 5].set_title(f"bags pred={prediction_bags}, target={bag_labels}")
        axes[row, 5].axis("off")

    fig.suptitle(
        f"OPT - Patient {id_p} - Visit {id_v}\n"
        f"Shape={cube.shape} | "
        f"Label={bag_labels} | "
        f"Prediction={prediction_bags} | "
        f"Spacing={ps}"
    )

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            patient_dir,
            f"OPT_cam_{id_p}_{id_v}_label_{bag_labels}_pred_{prediction_bags}.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return prediction_volume, prediction_bags

def display_train_val_loss(train_loss, val_loss, plot_dir):

    os.makedirs(plot_dir, exist_ok=True)

    plt.plot(
        range(1, (len(train_loss)) + 1),
        train_loss,
        label=f"Train_loss"
    )

    plt.plot(
        range(1, (len(train_loss)) + 1),
        val_loss,
        label=f"Val_loss"
    )

    plt.title("Training and validation losses")
    plt.xlabel("Epochs")
    plt.ylabel("Average loss")

    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"loss_curves.png"))
    plt.close()


def display_train_val_F1_score(train_loss, val_loss, plot_dir):

    os.makedirs(plot_dir, exist_ok=True)
    
    plt.plot(
        range(1, (len(train_loss)) + 1),
        train_loss,
        label=f"Train_F1"
    )

    plt.plot(
        range(1, (len(train_loss)) + 1),
        val_loss,
        label=f"Val_F1"
    )

    plt.title("Train_F1 and Val_F1 losses")
    plt.xlabel("Epochs")
    plt.ylabel("Average score")

    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"F1_acc_curves.png"))
    plt.close()
