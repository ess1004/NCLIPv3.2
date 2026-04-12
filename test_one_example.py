import argparse
import random

import torch
import numpy as np
from PIL import Image
import os
import CLIP_surgery as NCLIP
from CLIP_surgery.Discriminator import load_discriminator
from CLIP_surgery.Prompt_Learner import PromptLearner_PAD
from CLIP_surgery.Adaper import ResAdapter
from CLIP_surgery.MultiFusion import load_multifusion
from utils import visualization
from dataset.dataset import Dataset
from utils.logger import get_logger
from utils.other_utils import get_transform, str2bool
from utils.process_utils import process_text_features
from utils.tester import evaluation
from utils.visualization import visualizer, apply_ad_scoremap


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# from visualization import visualizer

# def visualizer(path, anomaly_map, img_size):
#     filename = os.path.basename(path)
#     dirname = os.path.dirname(path)
#     vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
#     mask = normalize(anomaly_map[0])
#     vis = apply_ad_scoremap(vis, mask)
#     vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
#     save_vis = os.path.join(dirname, f'anomaly_map_{filename}')
#     print(save_vis)
#     cv2.imwrite(save_vis, vis)

from scipy.ndimage import gaussian_filter
def test(args):
    # img_size = args.image_size
    # features_list = args.features_list
    # image_path = args.image_path

    device = "cuda" if torch.cuda.is_available() else "cpu"

    NCLIP_parameters = {"Prompt_length": args.n_ctx, "learnabel_text_embedding_depth": args.depth,
                        "learnabel_text_embedding_length": args.t_n_ctx}

    model, _ = NCLIP.load("ViT-L/14@336px", device=device,
                          download_root=args.pretrain_clip_root,
                          design_details=NCLIP_parameters)
    model.eval()

    preprocess, target_transform = get_transform(args)

    prompt_learner_PAD = PromptLearner_PAD(n_ctx=args.pad_n_ctx,  # 表示每个正常提示的前缀的词的数量
                                       n_pro=args.pad_n_pro,  # 每个batch正常Prompt的数量
                                       n_ctx_ab=args.pad_n_ctx_ab,
                                       n_pro_ab=args.pad_n_pro_ab,
                                       classname=["object"],
                                       clip_model=model.to("cpu"),
                                       design_details=NCLIP_parameters)
    adapter = ResAdapter(model.visual.output_dim)
    fusion = load_multifusion(args.multifusion_name, dim=model.visual.output_dim, num_layers=len(args.features_list))
    discriminator = load_discriminator(class_name=args.discriminator_name, dims=model.visual.output_dim, k=10)

    checkpoint = torch.load(args.checkpoint_path, map_location=torch.device(device))
    prompt_learner_PAD.load_state_dict(checkpoint["prompt_learner"])
    adapter.load_state_dict(checkpoint["adapter"])
    fusion.load_state_dict(checkpoint["fusion"])
    discriminator.load_state_dict(checkpoint["discriminator"])

    # 转移至相同device
    prompt_learner_PAD.to(device)
    adapter.to(device)
    fusion.to(device)
    model.to(device)

    model.eval()
    prompt_learner_PAD.eval()
    adapter.eval()
    fusion.eval()
    discriminator.eval()
    model.to(device)
    prompt_learner_PAD.to(device)
    adapter.to(device)
    fusion.to(device)
    discriminator.to(device)

    (text_features, loss_match_abnormal,
     text_ori_features) = process_text_features(prompt_learner_PAD, model)
    fig = {}
    fig['imgs_masks'] = []
    fig['anomaly_maps'] = []
    fig['imgs'] = []
    fig['names'] = []
    image_index = 0
    # prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id = None)
    # text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
    # text_features = torch.stack(torch.chunk(text_features, dim = 0, chunks = 2), dim = 1)
    # text_features = text_features/text_features.norm(dim=-1, keepdim=True)
    save_fig_dir = args.save_fig_dir
    image_dir = args.image_dir
    img_size = args.image_size

    for filename in os.listdir(image_dir):
        # 获取文件的完整路径
        image_path = os.path.join(image_dir, filename)
        img = Image.open(image_path)
        img = preprocess(img)
        print("img", img.shape)
        image = img.reshape(1, 3, img_size, img_size).to(device)

        fig['imgs'].append(np.array(image.cpu(), dtype=np.uint8))
        fig['names'].append(os.path.splitext(os.path.basename(image_path))[0])

        with torch.no_grad():
            image_features, patch_features = model.encode_image(image, features_list=args.features_list,
                                                                    VVatten_layers=args.VVatten_layers)
            # 增加映射层
            image_features = adapter(image_features, is_training=False)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            ## 图像Patch级部分
            # Patch-level similarity maps
            anomaly_map_list = []
            similarity_map_list = []
            patch_feature = fusion(patch_features)  # [8, 1369/1370, 768]
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

            if args.discriminator_name != "ori":
                # # [8]; [8, 1369]; [8, 518, 518, 2]; [8, 518, 518]
                (image_anomaly_scores, patch_anomaly_scores,
                 similarity_map, anomaly_map) = discriminator(patch_features=patch_feature,
                                                              text_features=text_features,
                                                              text_ori_features=text_ori_features,  # [1, 39, 768]
                                                              image_size=args.image_size)
            else:
                (image_anomaly_scores, patch_anomaly_scores,
                 similarity_map, anomaly_map) = discriminator(patch_features=patch_feature,
                                                              text_features=text_features,
                                                              image_features=image_features,
                                                              image_size=args.image_size)
            similarity, _ = NCLIP.compute_similarity(patch_feature,
                                                     text_features[0])  # text_features[0]:torch.Size([2, 768])
            # similarity_map = NCLIP.get_similarity_map(similarity[:, 1:, :], args.image_size).permute(0, 3, 1, 2)
            # if "AGFF" in args.multifusion_name:  # AGFF输出的不含CLStoken
            #     similarity_map_31 = NCLIP.get_similarity_map_without_Norm(similarity,
            #                                                               args.image_size)
            # else:
            similarity_map_31 = NCLIP.get_similarity_map_without_Norm(similarity[:, 1:, :],
                                                                      args.image_size)
            similarity_map_list.append(similarity_map_31.permute(0, 3, 1, 2))

            anomaly_map31 = (similarity_map_31[..., 1] + 1 - similarity_map_31[..., 0]) / 2.0
            anomaly_map_list.append(anomaly_map31)

            anomaly_map = torch.stack(anomaly_map_list)
            anomaly_map = anomaly_map.sum(dim=0)
            anomaly_map = torch.stack(  # shape:[1,518,518] 像素级异常mask预测
                [torch.from_numpy(gaussian_filter(i, sigma=args.sigma)) for i in anomaly_map.detach().cpu()], dim=0)

            fig['anomaly_maps'].append(anomaly_map.cpu().squeeze(0).numpy())
            # visualization.plot_sample_cv2(
            #     fig['names'],
            #     fig['imgs'],
            #     {'NCLIP': fig['anomaly_maps']},
            #     gts=None,
            #     save_folder=save_fig_dir
            # )# pathes, anomaly_map, img_size, save_path, cls_name
            cls_name = os.path.splitext(os.path.basename(image_path))[0]
            visualizer(image_path, anomaly_map.detach().cpu().numpy(),
                       args.image_size, save_fig_dir)
# path, anomaly_map, img_size path, anomaly_map, img_size, save_path



if __name__ == '__main__':
    parser = argparse.ArgumentParser("NCLIPv3", add_help=True)
    # paths
    parser.add_argument("--image_dir", type=str, help="path to test dataset")
    # model
    # paths
    parser.add_argument("--pretrain_clip_root", type=str, default="E:\\DeepLearning\\Pretrains\\cache\\CLIP",
                        help="pretrain clip model path")
    parser.add_argument("--save_path", type=str, default='./results/', help='path to save results')
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint/', help='path to checkpoint')
    # parser.add_argument("--logfile_name", type=str, default='test_log')
    # parser.add_argument("--need_visualization", type=str2bool, default=False, help="need save figures or not")
    parser.add_argument("--save_fig_dir", type=str, default="./results/result_figs", help="path to save figures")
    parser.add_argument("--metrics", type=str, nargs="+",
                        default=['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max',
                                 'pixel-pro'],
                        help="choose from:['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max', 'pixel-pro']")
    # model
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--adapter_name", type=str, default="NA")
    # choose from 'ABFA', 'AGFF', 'CFNet', 'CFP', 'CSEM', 'GLCF', 'RFM', 'NF'
    parser.add_argument("--multifusion_name", type=str, default=None)
    # choose from 'MHAxT', 'MHAM', 'TTAxT', 'TTAM', 'ori'
    parser.add_argument("--discriminator_name", type=str, default=None)
    parser.add_argument("--depth", type=int, default=9, help="image size")
    parser.add_argument("--n_ctx", type=int, default=12, help="zero shot")
    parser.add_argument("--t_n_ctx", type=int, default=4, help="zero shot")
    parser.add_argument("--pad_n_pro", type=int, default=3, help="zero shot")
    parser.add_argument("--pad_n_ctx", type=int, default=4, help="zero shot")
    parser.add_argument("--pad_n_pro_ab", type=int, default=4, help="zero shot")
    parser.add_argument("--pad_n_ctx_ab", type=int, default=1, help="zero shot")
    parser.add_argument("--VVatten_layers", type=int, default=20, help="VV attention features used")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3], help="zero shot")

    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--sigma", type=int, default=4, help="zero shot")
    # loss hyper parameter
    parser.add_argument("--align_lambda", type=float, default=0.1)
    parser.add_argument("--EMA_mode", type=str, default="cos_similarity", help="choose from cos_similarity distance")

    args = parser.parse_args()
    print(args)
    setup_seed(args.seed)
    test(args)
