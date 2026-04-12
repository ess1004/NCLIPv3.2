import cv2
import os
from utils.other_utils import normalize
import numpy as np

# def visualizer(pathes, anomaly_map, img_size, save_path, cls_name):
#     for idx, path in enumerate(pathes):
#         cls = path.split('/')[-2]
#         filename = path.split('/')[-1]
#         vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
#         mask = normalize(anomaly_map[idx])
#         vis = apply_ad_scoremap(vis, mask)
#         vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
#         save_vis = os.path.join(save_path, 'imgs', cls_name[idx], cls)
#         if not os.path.exists(save_vis):
#             os.makedirs(save_vis)
#         cv2.imwrite(os.path.join(save_vis, filename), vis)

def visualizer(path, anomaly_map, img_size, save_path):# , save_path=save_fig_dir, cls_name=cls_name+'visualizer'
    filename = os.path.basename(path)
    vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
    mask = normalize(anomaly_map[0])
    vis = apply_ad_scoremap(vis, mask)
    vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
    save_vis = os.path.join(save_path, f'anomaly_map_{filename}')
    save_dir = os.path.dirname(save_vis)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    cv2.imwrite(save_vis, vis)
    print(save_vis)

def apply_ad_scoremap(image, scoremap, alpha=0.5):
    np_image = np.asarray(image, dtype=float)
    scoremap = (scoremap * 255).astype(np.uint8)
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)

# copy from AdaCLIP
def plot_sample_cv2(names, imgs, scores_: dict, gts, save_folder=None):
    os.makedirs(save_folder, exist_ok=True)

    # get subplot number
    total_number = len(imgs)

    scores = scores_.copy()
    # normarlisze anomalies
    for k, v in scores.items():
        max_value = np.max(v)
        min_value = np.min(v)

        scores[k] = (scores[k] - min_value) / max_value * 255
        scores[k] = scores[k].astype(np.uint8)
    # draw gts
    if gts is not None:
        mask_imgs = []
        for idx in range(total_number):
            gts_ = gts[idx]
            mask_imgs_ = imgs[idx].copy()
            mask_imgs_[gts_ > 0.5] = (0, 0, 255)
            mask_imgs.append(mask_imgs_)

    # save imgs
    for idx in range(total_number):

        cv2.imwrite(os.path.join(save_folder, f'{names[idx]}_ori.jpg'), imgs[idx])
        if gts is not None:
            cv2.imwrite(os.path.join(save_folder, f'{names[idx]}_gt.jpg'), mask_imgs[idx])

        for key in scores:
            heat_map = cv2.applyColorMap(scores[key][idx], cv2.COLORMAP_JET)
            visz_map = cv2.addWeighted(heat_map, 0.5, imgs[idx], 0.5, 0)
            cv2.imwrite(os.path.join(save_folder, f'{names[idx]}_{key}.jpg'),
                        visz_map)