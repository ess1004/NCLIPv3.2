import CLIP_surgery as NCLIP  # ######
import argparse
import os
import re
import random
from tqdm import tqdm
from torch.utils.data import SubsetRandomSampler
import numpy as np
# from torchviz import make_dot
import warnings

from CLIP_surgery.Discriminator import load_discriminator
# from CLIP_surgery.Prompt_Learner.prompt_ensemble import   AnomalyCLIP_PromptLearner
from CLIP_surgery.Prompt_Learner import PromptLearner_PAD
# from CLIP_surgery.Prompt_Learner.forward import encode_text_features
from CLIP_surgery.Adaper import *
from CLIP_surgery.MultiFusion import load_multifusion
from dataset.dataset import Dataset, load_dataset
from utils.logger import get_logger
from utils.other_utils import get_transform, str2bool, DynamicSubsetSampler
from utils.process_utils import forward_process_pipline
from utils.tester import evaluation

# 更具体地只忽略来自torch.nn.functional的警告
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.functional", message="Torch was not compiled with flash attention")

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(args):
    # print(args)
    logger = get_logger(args.save_path, logfile_name=args.logfile_name)
    # 避免重复写入log冗余信息
    if not args.continue_from_checkpoint:
        for key, value in sorted(vars(args).items()):
            logger.info(f'{key} = {value}')

    preprocess, target_transform = get_transform(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    NCLIP_parameters = {"Prompt_length": args.n_ctx,
                          "learnabel_text_embedding_depth": args.depth,
                          "learnabel_text_embedding_length": args.t_n_ctx,
                          "n_ctx": args.pad_n_ctx,
                          "n_pro": args.pad_n_pro,
                          "n_ctx_ab": args.pad_n_ctx_ab,
                          "n_pro_ab": args.pad_n_pro_ab,}

    # 加载CLIP模型  # ViT-B/16  # ViT-B/32  # ViT-L/14@336px
    model, _ = NCLIP.load("ViT-L/14@336px", device=device,
                                    download_root=args.pretrain_clip_root,
                                    design_details = NCLIP_parameters)
    model.eval()
    # train_data = Dataset(root=args.train_data_path, transform=preprocess, target_transform=target_transform, dataset_name=args.train_data_name)
    train_data = load_dataset(root=args.train_data_path, transform=preprocess, target_transform=target_transform, dataset_name=args.train_data_name)
    if args.train_data_name in ["real-iad", "real", "iad", "realiad", "real_iad"]:
        sampler = DynamicSubsetSampler(dataset_size=len(train_data), subset_ratio=0.05)
        train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, sampler=sampler, pin_memory=True)
    else:
        # # 消融实验，辅助数据集样本量实验
        # sampler = DynamicSubsetSampler(dataset_size=len(train_data), subset_ratio=0.75)
        # train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, sampler=sampler, pin_memory=True)
        
        # 原代码
        train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, pin_memory=True)

    # 先将prompt_learner_PAD的classname沿用AnomalyCLIP的模式设为object
    prompt_learner_PAD = PromptLearner_PAD(n_ctx=args.pad_n_ctx,  # 表示每个正常提示的前缀的词的数量
                                       n_pro=args.pad_n_pro,  # 每个batch正常Prompt的数量
                                       n_ctx_ab=args.pad_n_ctx_ab,
                                       n_pro_ab=args.pad_n_pro_ab,
                                       classname=['object'],
                                       clip_model=model.to("cpu"),
                                       design_details=NCLIP_parameters)
    adapter = get_adapter(args.adapter_name, model.visual.output_dim)
    # fusion = load_multifusion(args.multifusion_name, dim=model.visual.output_dim)
    # ablation:backbone
    # fusion = load_multifusion(args.multifusion_name, dim=model.visual.output_dim, num_layers=2)
    fusion = load_multifusion(args.multifusion_name, dim=model.visual.output_dim, num_layers=len(args.features_list))
    discriminator = load_discriminator(class_name=args.discriminator_name, dims=model.visual.output_dim, k=args.top_k)

##########################################################################################
    # 从中间checkpoints继续训练
    epoch_number = 0
    if args.continue_from_checkpoint:
        checkpoint = torch.load(args.checkpoint_path)
        prompt_learner_PAD.load_state_dict(checkpoint["prompt_learner"])
        adapter.load_state_dict(checkpoint["adapter"])
        fusion.load_state_dict(checkpoint["fusion"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        print(f"checkpoint:{args.checkpoint_path} loaded")

        match = re.search(r'epoch_(\d+)\.pth', args.checkpoint_path)
        epoch_number = int(match.group(1))

    # 转移至相同device
    prompt_learner_PAD.to(device)
    model.to(device)
    adapter.to(device)
    fusion.to(device)
    discriminator.to(device)

    # model.visual.DAPM_replace(DPAM_layer=20)
    ###Optimizer #######################################################################################
    # optimizer_PAD = torch.optim.SGD(prompt_learner_PAD.parameters(), lr=args.learning_rate, momentum=args.momentum,
    #                             weight_decay=args.weight_decay)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_PAD, T_max=args.epoch, eta_min=1e-5)
    optimizer_PAD = torch.optim.AdamW(prompt_learner_PAD.parameters(), lr=args.promptlearner_learning_rate,
                                      betas=(0.9, 0.999), weight_decay=args.weight_decay)
    optimizer_adapter = torch.optim.AdamW(adapter.parameters(), lr=args.adapter_learning_rate,
                                          betas=(0.9, 0.999), weight_decay=args.weight_decay)
    optimizer_fusion = torch.optim.AdamW(fusion.parameters(), lr=args.fusion_learning_rate,
                                         betas=(0.9, 0.999), weight_decay=args.weight_decay)
    optimizer_discriminator = torch.optim.AdamW(discriminator.parameters(), lr=args.discriminator_learning_rate,
                                                betas=(0.9, 0.999), weight_decay=args.weight_decay)
    # 如果是继续训练，加载优化器状态
    if args.continue_from_checkpoint:
        if "optimizer_PAD" in checkpoint:
            optimizer_PAD.load_state_dict(checkpoint["optimizer_PAD"])
        if "optimizer_adapter" in checkpoint:
            optimizer_adapter.load_state_dict(checkpoint["optimizer_adapter"])
        if "optimizer_fusion" in checkpoint:
            optimizer_fusion.load_state_dict(checkpoint["optimizer_fusion"])
        if "optimizer_discriminator" in checkpoint:
            optimizer_discriminator.load_state_dict(checkpoint["optimizer_discriminator"])

    # Scheduler ###################
    scheduler_PAD = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_PAD, T_max=args.epoch,
                                                               eta_min=args.promptlearner_learning_rate / 10)
    scheduler_adapter = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adapter, T_max=args.epoch,
                                                                   eta_min=args.adapter_learning_rate / 10)
    scheduler_fusion = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_fusion, T_max=args.epoch,
                                                                  eta_min=args.fusion_learning_rate / 50)
    scheduler_discriminator = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_discriminator, T_max=args.epoch,
                                                                         eta_min=args.discriminator_learning_rate / 50)

    # # losses
    # loss_focal = FocalLoss()
    # loss_dice = BinaryDiceLoss()
    # loss_trip = TripletLoss(margin=0.0)

    # loss_record = {
    #     'Focal': [],
    #     'Dice': [],
    #     'EMA': [],
    #     'Align': [],
    #     'Image': [],
    # }
    for epoch in tqdm(range(epoch_number, args.epoch)):
        args.Ep_count = epoch+1
        # loss_list = []
        # image_loss_list = []
        forward_process_pipline(model, prompt_learner_PAD, adapter, fusion, discriminator,
                                device=device, mode="train", logger=logger, args=args,
                                optimizer_PAD=optimizer_PAD, optimizer_adapter=optimizer_adapter, optimizer_fusion=optimizer_fusion,
                                optimizer_discriminator=optimizer_discriminator,
                                scheduler_PAD=scheduler_PAD, scheduler_adapter=scheduler_adapter, scheduler_fusion=scheduler_fusion,
                                scheduler_discriminator=scheduler_discriminator,
                                dataloader=train_dataloader, epoch_number=epoch_number, epoch=epoch)


        # test model
        if args.need_validation and epoch >= 0:
        # if args.need_validation and (epoch+1) % 5 == 0:
            model.eval()
            # preprocess, target_transform = get_transform(args)
            test_data = Dataset(root=args.test_data_path, transform=preprocess, target_transform=target_transform,
                                dataset_name=args.test_data_name)
            # logger.info(
            #     '=============================Testing epoch:{},test data:{}===================================='.format(
            #         epoch + 1,
            #         test_data.dataset_name))
            evaluation(model, prompt_learner_PAD, adapter, fusion, discriminator,
                       test_data, device, logger, args,
                       # need_obj_level_result=False,
                       need_visualization=False,)


        # save model
        if (epoch + 1) % args.save_freq == 0:
            ckp_path = os.path.join(args.save_path, 'epoch_' + str(epoch + 1) + '.pth')
            torch.save({"prompt_learner": prompt_learner_PAD.state_dict(),
                        "adapter": adapter.state_dict(),
                        "fusion": fusion.state_dict(),
                        "discriminator": discriminator.state_dict(),
                        "optimizer_PAD": optimizer_PAD.state_dict(),
                        "optimizer_adapter": optimizer_adapter.state_dict(),
                        "optimizer_fusion": optimizer_fusion.state_dict(),
                        "optimizer_discriminator": optimizer_discriminator.state_dict(),
                        }, ckp_path)
    # logger.info(f'All Loss:{loss_record}')

    # finally
    logger.info(f"best epochs:{args.best_epochs}\nbest metrics:{args.best_metrics}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("NCLIP_v3.2", add_help=True)
    parser.add_argument("--pretrain_clip_root", type=str, default="E:\\DeepLearning\\Pretrains\\cache\\CLIP", help="pretrain clip model path")
    parser.add_argument("--train_data_name", type=str, default='visa', help="train dataset name")
    parser.add_argument("--train_data_path", type=str, default="./data/visa", help="train dataset path")
    parser.add_argument("--save_path", type=str, default='./checkpoint', help='path to save results')
    parser.add_argument("--logfile_name", type=str, default='Training_log')
    # resume training from checkpoint
    parser.add_argument("--continue_from_checkpoint", type=str2bool, default=False, help="continue training from checkpoint")
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint/', help='path to checkpoint')
    # validation args
    parser.add_argument("--need_validation", type=str2bool, default=False)
    parser.add_argument("--test_data_path", type=str, default="./data/mvtec", help="evaluation dataset path")
    parser.add_argument("--test_data_name", type=str, default='mvtec', help="validation dataset name")
    parser.add_argument("--sigma", type=int, default=4, help="zero shot")
    parser.add_argument("--metrics", type=str, nargs="+", default=['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max', 'pixel-pro'],
                        help="choose from:['image-auroc', 'image-ap', 'image-f1max', 'pixel-auroc', 'pixel-ap', 'pixel-f1max', 'pixel-pro']")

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
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3], help="zero shot")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument("--top_k", type=int, default=10, help="discriminator top k")

    parser.add_argument("--epoch", type=int, default=15, help="train epochs")
    parser.add_argument("--fusion_learning_rate", type=float, default=1e-4, help="learning rate for fusion model")
    parser.add_argument("--adapter_learning_rate", type=float, default=1e-5, help="learning rate for adapter")
    parser.add_argument("--promptlearner_learning_rate", type=float, default=1e-3, help="learning rate for prompt learner")
    parser.add_argument("--discriminator_learning_rate", type=float, default=1e-4, help="learning rate for discriminator")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--print_freq", type=int, default=1, help="print frequency")
    parser.add_argument("--save_freq", type=int, default=1, help="save frequency")
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--device", type=str, default='cpu')
    # PAD新加params
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    # loss hyper parameter
    parser.add_argument("--align_lambda", type=float, default=0.1)
    parser.add_argument("--EMA_mode", type=str, default="distance", help="choose from cos_similarity distance")

    args = parser.parse_args()

    if args.multifusion_name and args.multifusion_name.lower() == 'none':
        args.multifusion_name = None
    if args.discriminator_name and args.discriminator_name.lower() == 'none':
        args.discriminator_name = None
    setup_seed(args.seed)
    train(args)

