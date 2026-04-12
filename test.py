import argparse
import random
import torch
import numpy as np

import CLIP_surgery as NCLIP
from CLIP_surgery.Discriminator import load_discriminator
from CLIP_surgery.Prompt_Learner import PromptLearner_PAD
from CLIP_surgery.Adaper import ResAdapter
from CLIP_surgery.MultiFusion import load_multifusion

from dataset.dataset import Dataset, load_dataset
from utils.logger import get_logger
from utils.other_utils import get_transform, str2bool
from utils.tester import evaluation

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test(args):
    # img_size = args.image_size
    # features_list = args.features_list
    # dataset_dir = args.test_data_path
    # save_path = args.save_path
    # dataset_name = args.test_data_name

    logger = get_logger(args.save_path, logfile_name=args.logfile_name)
    for key, value in sorted(vars(args).items()):
        logger.info(f'{key} = {value}')

    device = "cuda" if torch.cuda.is_available() else "cpu"

    NCLIP_parameters = {"Prompt_length": args.n_ctx, "learnabel_text_embedding_depth": args.depth,
                              "learnabel_text_embedding_length": args.t_n_ctx}

    model, _ = NCLIP.load("ViT-L/14@336px", device=device,
                                    download_root=args.pretrain_clip_root,
                                    design_details=NCLIP_parameters)
    model.eval()

    preprocess, target_transform = get_transform(args)
    test_data = load_dataset(root=args.test_data_path, transform=preprocess, target_transform=target_transform, dataset_name=args.test_data_name)

    # prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), NCLIP_parameters)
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
    
    # 如果是消融实验（discriminator_name为"ori"），则跳过加载discriminator的state_dict
    if args.discriminator_name.lower() != "ori":
        discriminator.load_state_dict(checkpoint["discriminator"])
    else:
        logger.info("Ablation study: skipping discriminator state_dict loading for 'ori' discriminator")
        logger.info("Using dummy discriminator with random initialization")
    # print(f"checkpoint:{args.checkpoint_path} loaded")
    logger.info(f"checkpoint:{args.checkpoint_path} loaded")

    # 转移至相同device
    prompt_learner_PAD.to(device)
    adapter.to(device)
    fusion.to(device)
    model.to(device)

    # model.visual.DAPM_replace(DPAM_layer=20)

    evaluation(model, prompt_learner_PAD, adapter, fusion, discriminator,
               test_data, device, logger, args,
               # need_obj_level_result=True,
               need_visualization=args.need_visualization,
               save_fig_dir=args.save_fig_dir)


if __name__ == '__main__':
    def str2bool(v):
        return str(v).lower() in ('1', 'true', 'yes', 'y')
    
    parser = argparse.ArgumentParser("NCLIPv3", add_help=True)
    # paths
    parser.add_argument("--pretrain_clip_root", type=str, default="E:\\DeepLearning\\Pretrains\\cache\\CLIP",
                        help="pretrain clip model path")
    parser.add_argument("--test_data_name", type=str, default='mvtec')
    parser.add_argument("--test_data_path", type=str, default="./data/visa", help="path to test dataset")
    parser.add_argument("--save_path", type=str, default='./results/', help='path to save results')
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint/', help='path to checkpoint')
    parser.add_argument("--logfile_name", type=str, default='test_log')
    parser.add_argument("--need_visualization", type=str2bool, default=False, help="need save figures or not")
    parser.add_argument("--save_fig_dir", type=str, default="./results/result_figs", help="path to save figures")
    parser.add_argument("--metrics", type=str, nargs="+", default=['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max', 'pixel-pro'],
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

    parser.add_argument('--need_gradcam', type=str2bool, default=False)
    parser.add_argument('--gradcam_save_dir', type=str, default=None)

    
    args = parser.parse_args()
    if args.multifusion_name and args.multifusion_name.lower() == 'none':
        args.multifusion_name = None
    # print(args)
    setup_seed(args.seed)
    test(args)
