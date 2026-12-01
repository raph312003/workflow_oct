import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from pytorch_grad_cam.utils.image import show_cam_on_image
import torch
import cv2

from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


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


# def show_oct_cam(
#     cube,
#     cam,
#     cam_model,
#     patient_dir,
#     id_p,
#     id_v,
#     ps,
#     bag_label,
#     prediction,
#     bag_ids,
#     scan_indices
# ):

#     prediction = prediction.cpu().item()

#     n = cube.shape[0]

#     idx = sorted(set([0, n // 4, n // 2, 3 * n // 4, n - 1]))

#     asp = (ps[0] / ps[1]) if ps else "auto"

#     cam_model.bag_ids = bag_ids
#     cam_model.scan_indices = scan_indices
#     cam_model.num_bags = 1

#     with torch.enable_grad():

#         print("cube", cube.shape)
#         grayscale_cams = cam(
#             input_tensor=cube,
#             targets=[ClassifierOutputTarget(0)]
#         )

#     fig, axes = plt.subplots(
#         len(idx), 4,
#         figsize=(12, 4 * len(idx))
#     )

#     for ax, i in zip(np.atleast_1d(axes), idx):

#         bscan = cube[i, 0].detach().cpu().numpy()

#         cam_map = grayscale_cams[i]

#         ax[0].imshow(bscan, cmap="gray", aspect=asp)
#         ax[0].set_title(f"B-scan {i}")

#         ax[1].imshow(cam_map, cmap="jet")
#         ax[1].set_title("Grad-CAM")

#         ax[2].imshow(bscan, cmap="gray", aspect=asp)
#         ax[2].imshow(cam_map, cmap="jet", alpha=0.4)
#         ax[2].set_title("Overlay")

#         ax[3].axis("off")

#     plt.tight_layout()
#     plt.show()


def show_oct_cam(
    cube,
    cam,
    patient_dir,
    id_p,
    id_v,
    ps,
    bag_labels,
    prediction,
    bag_ids,
    scan_indices
):

    prediction = prediction.cpu().item() if torch.is_tensor(prediction) else prediction

    n = cube.shape[0]

    # Sélection uniforme de 5 B-scans
    idx = sorted(set([
        0,
        n // 4,
        n // 2,
        3 * n // 4,
        n - 1
    ]))

    asp = (ps[0] / ps[1]) if ps else "auto"

    

    # Calcul des deux Grad-CAM une seule fois par volume
    with torch.enable_grad():

        target = ClassifierOutputTarget(int(prediction))
        
        grayscale_cams = cam(
            input_tensor=cube,
            targets=[target]
        )

        # grayscale_cams_0 = cam(
        #     input_tensor=cube,
        #     targets=[ClassifierOutputTarget(0)]
        # )

        # grayscale_cams_1 = cam(
        #     input_tensor=cube,
        #     targets=[ClassifierOutputTarget(1)]
        # )

    # print("CAM target 0:", grayscale_cams_0.shape)
    # print("CAM target 1:", grayscale_cams_1.shape)
    print("CAM target 1:", grayscale_cams.shape)

    fig, axes = plt.subplots(
        len(idx),
        3,#5
        figsize=(18, 4 * len(idx))
    )

    if len(idx) == 1:
        axes = axes[np.newaxis, :]

    for row, i_n in enumerate(idx):

        # Image OCT
        bscan = cube[i_n, 0].detach().cpu().numpy()

        # CAM correspondante
        # cam_0 = grayscale_cams_0[i_n]
        # cam_1 = grayscale_cams_1[i_n]
        cam = grayscale_cams[i_n]

        # Seuils pour les masques
        threshold = 0.7

        # mask_0 = (cam_0 >= threshold).astype(np.uint8)
        # mask_1 = (cam_1 >= threshold).astype(np.uint8)
        mask = (cam >= threshold).astype(np.uint8)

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
            cam,
            cmap="jet",
            alpha=0.5,
            vmin=0,
            vmax=1,
            aspect=asp
        )
        axes[row, 1].set_title("Grad-CAM Target 0")
        axes[row, 1].axis("off")

        # # Grad-CAM Target 1
        # axes[row, 2].imshow(
        #     bscan,
        #     cmap="gray",
        #     aspect=asp
        # )
        # axes[row, 2].imshow(
        #     cam_1,
        #     cmap="jet",
        #     alpha=0.5,
        #     vmin=0,
        #     vmax=1,
        #     aspect=asp
        # )
        # axes[row, 2].set_title("Grad-CAM Target 1")
        # axes[row, 2].axis("off")

        # Masque Target 0
        axes[row, 2].imshow(
            mask,
            cmap="gray",
            aspect=asp
        )
        axes[row, 2].set_title("Mask Target 0")
        axes[row, 2].axis("off")

        # # Masque Target 1
        # axes[row, 4].imshow(
        #     mask_1,
        #     cmap="gray",
        #     aspect=asp
        # )
        # axes[row, 4].set_title("Mask Target 1")
        # axes[row, 4].axis("off")

    fig.suptitle(
        f"OPT - Patient {id_p} - Visit {id_v}\n"
        f"Shape={cube.shape} | "
        f"Label={bag_labels} | "
        f"Prediction={prediction} | "
        f"Spacing={ps}"
    )

    plt.tight_layout()

    fig.savefig(
        os.path.join(
            patient_dir,
            f"OPT_cam_{id_p}_{id_v}_label_{bag_labels}_pred_{prediction}.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)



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



# def show_oct_cam(cube, cam, cam_model, patient_dir, id_p, id_v, ps, bag_labels, prediction, bag_ids, scan_indices):
#     prediction = prediction.cpu().numpy().item()
    
#     n = cube[:,0,:,:].cpu().numpy().shape[0]
#     idx = [0, n // 4, n // 2, 3 * n // 4, n - 1]
#     idx = sorted(set(idx))

#     # ps = pixel_spacing(ds)
#     asp = (ps[0] / ps[1]) if ps else "auto"

#     cam_model.bag_ids = bag_ids
#     cam_model.scan_indices = scan_indices
#     cam_model.num_bags = 1

#     fig, axes = plt.subplots(
#         len(idx), 4,
#         figsize=(12, 4 * len(idx))
#     )

#     for ax, i_n in zip(np.atleast_1d(axes), idx):

#         visualizations_0 = []
#         visualizations_1 = []

#         for i in range(cube.shape[0]):

#             bscan = cube[i:i+1]  # [1, 1, H, W]
#             # bscan = bscan.transpose(2, 3)

#             with torch.enable_grad():
#                 print("bscan.shape", bscan.shape)
#                 grayscale_cam_0 = cam(input_tensor=bscan, targets=[BinaryClassifierOutputTarget(0)])[0]
#                 grayscale_cam_1 = cam(input_tensor=bscan, targets=[BinaryClassifierOutputTarget(1)])[0]

#             bscan_np = bscan[0, 0].detach().cpu().numpy()

#             bscan_rgb = np.repeat(
#                 bscan_np[..., None],
#                 3,
#                 axis=-1
#             )

#             visualization_0 = show_cam_on_image(
#                 bscan_rgb.astype(np.float32),
#                 grayscale_cam_0,
#                 use_rgb=True
#             )

#             visualization_1 = show_cam_on_image(
#                 bscan_rgb.astype(np.float32),
#                 grayscale_cam_1,
#                 use_rgb=True
#             )

#             visualizations_0.append(visualization_0)
#             visualizations_1.append(visualization_1)

#         arr_vis_0 = np.array(visualizations_0)
#         arr_vis_1 = np.array(visualizations_1)

#         ax[0].imshow(
#             arr_vis_0[i_n], # autoscale(cube[i])
#             cmap="gray",
#             aspect=asp
#         )
#         ax[0].set_title(f"B-scan (y=0) {i_n}/{n-1}")
#         ax[0].axis("off")

#         ax[1].imshow(
#             arr_vis_1[i_n], # autoscale(cube[i])
#             cmap="gray",
#             aspect=asp
#         )
#         ax[1].set_title(f"B-scan (y=1) {i_n}/{n-1}")
#         ax[1].axis("off")

#         threshold = 0.7

#         mask = (grayscale_cam_1 >= threshold).astype(np.uint8)

#         # contours
#         contours, hierarchy = cv2.findContours(
#             mask,
#             cv2.RETR_EXTERNAL,
#             cv2.CHAIN_APPROX_SIMPLE
#         )

#         # print(len(contours))

#         # Identifiant chaque contours
#         labeled_mask = np.zeros(mask.shape, dtype=np.uint16)

#         for i, contour in enumerate(contours, start=1):

#             cv2.drawContours(
#                 labeled_mask,
#                 [contour],
#                 contourIdx=-1,
#                 color=int(i),
#                 thickness=cv2.FILLED
#             )

#         # print("Nombre de régions :", len(contours))

#         _, bmask = bounding_boxs_lesions(labeled_mask, contours)

#         # Conversion CAM into mask
#         ax[2].imshow(
#             mask, # autoscale(cube[i])
#             cmap="gray",
#             aspect=asp
#         )
#         ax[2].set_title(f"B-scan (y=0) {i_n}/{n-1}")
#         ax[2].axis("off")

#         # Bounding boxes for different lesion
#         ax[3].imshow(
#             bmask, # autoscale(cube[i])
#             cmap="nipy_spectral",
#             aspect=asp
#         )
#         ax[3].set_title(f"B-scan (y=0) {i_n}/{n-1}")
#         ax[3].axis("off")

#     fig.suptitle(
#         # f"OPT - {ds.get('ImageLaterality', '?')} "
#         f"- {cube.shape} "
#         f"range [{cube.min():.0f}, {cube.max():.0f}] "
#         f"spacing={ps} "
#     )

#     fig.savefig(
#         os.path.join(patient_dir, f"OPT_cam_{id_p}_{id_v}_label_{bag_labels}_pred_{prediction}.png"),
#         dpi=200,
#         bbox_inches="tight"
#     )
#     plt.close(fig)
