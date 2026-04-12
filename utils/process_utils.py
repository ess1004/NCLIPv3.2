

import os
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
from uu import decode
import CLIP_surgery as NCLIP
from CLIP_surgery.Adaper import *
from utils.loss import FocalLoss, BinaryDiceLoss, TripletLoss, FusionLoss_Deepseek
from utils.gradcam_texd_inline import InlineTokenGradCAM
from utils.gradcam_texd import save_gradcam_overlay_bgr, save_gradcam_overlay_masked_bgr

def process_text_features(prompt_learner_PAD, model):
    # prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)
    """
    原始Anomaly CLIP的promptlearner输出的尺寸：
    prompts:[2, 77, 768]
    tokenized_prompts:[2, 77]
    compound_prompts_text:里面包含了多(8)个 nn.Parameter 对象，每个 nn.Parameter 都是一个形状为 (self.text_encoder_n_ctx, ctx_dim) 的张量。
        ParameterList(
            (0): Parameter containing: [torch.float32 of size 4x768 (cuda:0)]
            ...
    """
    # (text_features, loss_match_abnormal,
    #  normal_text_features_anchor,
    #  abnormal_text_features_anchor) = encode_text_features(prompt_learner_PAD, model)

    # Process text encoding
    (NPs, MAPs, LAPs,
     tokenized_normal_prompts,
     tokenized_abnormal_prompts_handle,
     tokenized_abnormal_prompts_learned,
     compound_prompts_text) = prompt_learner_PAD()

    num_NPs = NPs.shape[0]
    num_MAPs = MAPs.shape[0]
    prompts = torch.cat([NPs, MAPs, LAPs], dim=0)
    tokenized_prompts = torch.cat((tokenized_normal_prompts,
                                   tokenized_abnormal_prompts_handle,
                                   tokenized_abnormal_prompts_learned), dim=0)
    # 文本encode
    out_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()

    normal_text_features = out_features[:num_NPs]  # [num_NPs, dim]
    MAPs_text_features = out_features[num_NPs:num_NPs + num_MAPs]
    LAPs_text_features = out_features[num_NPs + num_MAPs:]
    abnormal_text_features = torch.cat([MAPs_text_features, LAPs_text_features], dim=0)

    # 获取text_features:[1, 2, dim]
    normal_text_features_ahchor = normal_text_features.mean(dim=0).unsqueeze(0)  # [1, dim]
    normal_text_features_ahchor = normal_text_features_ahchor / normal_text_features_ahchor.norm(dim=-1, keepdim=True)
    abnormal_text_features_ahchor = abnormal_text_features.mean(dim=0).unsqueeze(0)
    abnormal_text_features_ahchor = abnormal_text_features_ahchor / abnormal_text_features_ahchor.norm(dim=-1,
                                                                                                       keepdim=True)
    # 合并text feature
    text_features = torch.cat([normal_text_features_ahchor, abnormal_text_features_ahchor], dim=0)
    text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)

    # L_align
    mean_ad_handle = torch.mean(F.normalize(MAPs_text_features, dim=-1), dim=0)
    mean_ad_learned = torch.mean(F.normalize(LAPs_text_features, dim=-1), dim=0)
    loss_match_abnormal = (mean_ad_handle - mean_ad_learned).norm(dim=0) ** 2.0

    return (text_features, loss_match_abnormal,
            torch.cat((normal_text_features, abnormal_text_features), dim=0).unsqueeze(0)  # 形状 [1, 39, 768],
            )


def forward_process_pipline(model, prompt_learner_PAD, adapter, fusion,
                            discriminator,
                            device, mode, dataloader, logger,
                            **kwargs):

    args = kwargs['args']
    # Set evaluation or training mode
    model.eval()
    if mode == "train":
        is_training = True
        # prompt_learner.train()
        prompt_learner_PAD.train()
        adapter.train()
        fusion.train()
        discriminator.train()
    elif mode == "evaluation":
        is_training = False
        prompt_learner_PAD.eval()
        adapter.eval()
        fusion.eval()
        discriminator.eval()
        results = kwargs.get('results')


        # Grad-CAM 控制参数（若 args 中没有则使用安全默认值）
        need_gradcam = getattr(args, 'need_gradcam', False)
        gradcam_save_dir = getattr(args, 'gradcam_save_dir', None)
        inline_cam = None
        # if need_gradcam and args.discriminator_name not in (None, "ori"):
        #     inline_cam = InlineTokenGradCAM(discriminator, target_linear=discriminator.mlp[0])

        inline_cam = InlineTokenGradCAM(discriminator, target_linear=discriminator.mlp[0])

    else:
        raise ValueError("mode must be 'train' or 'evaluation'")

    # Transfer to device
    model.to(device)
    prompt_learner_PAD.to(device)
    adapter.to(device)
    fusion.to(device)
    discriminator.to(device)

    # Initialize loss functions
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    loss_trip = TripletLoss(margin=0.0, mode=args.EMA_mode)
    loss_fusion = FusionLoss_Deepseek(lambda1=3.0, lambda2=1.0,
                                      lambda3=5e-3, alpha=0.5)
    loss_list = []
    image_loss_list = []
    loss_record = {
        'Focal': [],
        'Dice': [],
        'EMA': [],
        'Align': [],
        'Image': [],
        'Fusion': [],
    }

    if mode == "evaluation":
    # 评估时只需生成一次文本编码
    # Process text features
        (text_features, loss_match_abnormal,
         text_ori_features) = process_text_features(prompt_learner_PAD, model)

    counter = 0
    if mode == "train":
        epoch = kwargs.get('epoch')
        progress_bar = tqdm(dataloader,
                            desc=f'Epoch {epoch + 1}/{args.epoch}',
                            leave=False)
        optimizer_PAD = kwargs.get('optimizer_PAD')
        optimizer_adapter = kwargs.get('optimizer_adapter')
        optimizer_fusion = kwargs.get('optimizer_fusion')
        optimizer_discriminator = kwargs.get('optimizer_discriminator')
        scheduler_PAD = kwargs.get('scheduler_PAD')
        scheduler_adapter = kwargs.get('scheduler_adapter')
        scheduler_fusion = kwargs.get('scheduler_fusion')
        scheduler_discriminator = kwargs.get('scheduler_discriminator')
    else:
        progress_bar = tqdm(dataloader,
                            leave=False)
        fig = {}
        fig['imgs_masks'] = []
        fig['anomaly_maps'] = []
        fig['imgs'] = []
        fig['names'] = []
        image_index = 0

    for items in progress_bar:
        counter += 1
        image = items['img'].to(device)
        label = items['anomaly']

        gt_mask = items['img_mask']
        if mode == "train":
            gt_mask = gt_mask.squeeze().to(device)
            gt_mask[gt_mask > 0.5] = 1
            gt_mask[gt_mask <= 0.5] = 0

        elif mode == "evaluation":
            image = items['img'].to(device)
            cls_name = items['cls_name']
            gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
            results[cls_name[0]]['imgs_masks'].append(gt_mask)  # px
            results[cls_name[0]]['gt_sp'].extend(items['anomaly'].detach().cpu())
            gt_mask = gt_mask.squeeze(0).squeeze(0)
            fig['imgs_masks'].append(gt_mask.numpy())
            gt_mask = gt_mask.to(device)

            # 在evaluation中，需要保存分割图像时：
            if kwargs.get('need_visualization'):
                path = items['img_path']
                for _path in path:
                    vis_image = cv2.resize(cv2.imread(_path), (args.image_size, args.image_size))
                    fig['imgs'].append(vis_image)
                cls_name = items['cls_name']
                for _cls_name in cls_name:
                    image_index += 1
                    fig['names'].append('{:}-{:03d}'.format(_cls_name, image_index))

        ##############################  图像Image级部分encode  ############################################
        # Encode image features
        with torch.no_grad():
            # Apply VV attention to the layer from 6 to 24
            # VVatten_layers represents the number of layer refined by VV attention from top to bottom
            # VVatten_layers = 1, no DPAM is used
            # VVatten_layers = 20 as default
            # print(args)
            image_features, patch_features = model.encode_image(image, features_list=args.features_list,
                                                                VVatten_layers=args.VVatten_layers)
            # patch_features:list[tensor[8, 1370, 768], ...]

        # 增加映射层
        image_features = adapter(image_features, is_training=is_training)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)


###############################  处理文本部分  ##########################################
        if mode == "train":
            # Process text features
            (text_features, loss_match_abnormal,
             text_ori_features) = process_text_features(prompt_learner_PAD, model)


######################################  图像Patch级部分 多层特征融合 ###########################################
        # Patch-level similarity maps
        anomaly_map_list = []
        similarity_map_list = []
        fusion_loss = 0
        if args.discriminator_name is not None:
            if inline_cam is not None and kwargs.get('need_visualization'):
                inline_cam.register()

            patch_feature = fusion(patch_features)  # [8, 1369/1370, 768]
            patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

            fusion_loss = loss_fusion(patch_features=patch_features, fusion_features=patch_feature)
            """
            # [8]; [8, 1369]; [8, 1369, 2]; [8, 518, 518]
            return image_anomaly_scores, patch_anomaly_scores, similarity, anomaly_map
            """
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
                

            # 用第一次前向得到的 score 做一次 backward -> CAM
            if inline_cam is not None and kwargs.get('need_visualization'):
                try:
                    score = image_anomaly_scores[0]  # batch_size=1
                    cam_tokens = inline_cam.build_cam(score, sample_idx=0, retain_graph=True)
                    h, w = int(cam_tokens.numel() ** 0.5), int(cam_tokens.numel() ** 0.5)
                    cam_up = torch.nn.functional.interpolate(
                        cam_tokens.view(1,1,h,w),
                        size=(args.image_size, args.image_size),
                        mode='bilinear', align_corners=False
                    ).squeeze(0).squeeze(0)

                    img_path = items['img_path'][0]
                    vis_bgr = cv2.resize(cv2.imread(img_path), (args.image_size, args.image_size))
                    if gradcam_save_dir is not None:
                        subdir = os.path.join(gradcam_save_dir, str(args.test_data_name), str(cls_name[0]))


                        original_filename = os.path.basename(img_path)
                        name_without_ext = os.path.splitext(original_filename)[0]
                        out_path = os.path.join(subdir, f"{name_without_ext}_{counter:04d}_gradcam.jpg")

                        # save_gradcam_overlay_masked_bgr(
                        #             vis_bgr, cam_up, out_path,
                        #             alpha_high=getattr(args, 'gradcam_alpha', 0.6),
                        #             thresh=getattr(args, 'gradcam_thresh', 0.30),
                        #             soft=getattr(args, 'gradcam_soft', True),
                        #             gamma=getattr(args, 'gradcam_gamma', 1.5),      # 常用 1.2~2.0
                        #             blur_ksize=getattr(args, 'gradcam_blur', 9),    # 常用 7/9/11
                        #             use_percentile=getattr(args, 'gradcam_use_pct', False),
                        #             percentile=getattr(args, 'gradcam_pct', 80)
                        #             )
                        # 标准全图叠加（默认 alpha=0.5，可通过 args.gradcam_alpha 配置）
                        save_gradcam_overlay_bgr(
                            vis_bgr,
                            cam_up,  # 已在 InlineTokenGradCAM 中做过 ReLU+min-max+[0,1] 归一化
                            out_path,
                            alpha=getattr(args, 'gradcam_alpha', 0.5)
                        )
                except Exception as e:
                    print(f"单样本处理失败: {e}")
                finally:
                    inline_cam.remove()


            # similarity_map[8, 518, 518, 2]
            # similarity_map_list.append(similarity_map.permute(0, 3, 1, 2))
            ############# 3.1版本改动：将  #######################################################
            similarity, _ = NCLIP.compute_similarity(patch_feature, text_features[0])  # text_features[0]:torch.Size([2, 768])
            # similarity_map = NCLIP.get_similarity_map(similarity[:, 1:, :], args.image_size).permute(0, 3, 1, 2)
            if "AGFF" in args.multifusion_name:  # AGFF输出的不含CLStoken
                similarity_map_31 = NCLIP.get_similarity_map_without_Norm(similarity,
                                                                       args.image_size)
            else:
                similarity_map_31 = NCLIP.get_similarity_map_without_Norm(similarity[:, 1:, :],
                                                                       args.image_size)
            similarity_map_list.append(similarity_map_31.permute(0, 3, 1, 2))
            if mode == "evaluation":
                anomaly_map31 = (similarity_map_31[..., 1] + 1 - similarity_map_31[..., 0]) / 2.0
                anomaly_map_list.append(anomaly_map31)

        else:  # discriminator_name == None
            if args.multifusion_name is not None:
                patch_feature = fusion(patch_features)
                patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

                fusion_loss = loss_fusion(patch_features=patch_features, fusion_features=patch_feature)

                similarity, _ = NCLIP.compute_similarity(patch_feature, text_features[0])

                if "AGFF" in args.multifusion_name:  # AGFF输出的不含CLStoken
                    similarity_map = NCLIP.get_similarity_map_without_Norm(similarity,
                                                                           args.image_size)
                else:
                    similarity_map = NCLIP.get_similarity_map_without_Norm(similarity[:, 1:, :],
                                                                           args.image_size)

                similarity_map_list.append(similarity_map.permute(0, 3, 1, 2))
                if mode == "evaluation":
                    anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
                    anomaly_map_list.append(anomaly_map)

            else:# 没有Discriminator且不添加fusion模块
                    # logger.info('!!!!!!!!!!!!你没用Multi Fusion模块!!!!!!!!!!!!!!!!!')
                for idx, patch_feature in enumerate(patch_features):
                    if idx >= args.feature_map_layer[0]:
                        patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                        similarity, _ = NCLIP.compute_similarity(patch_feature, text_features[0])
                        similarity_map = NCLIP.get_similarity_map_without_Norm(similarity[:, 1:, :],
                                                                               args.image_size)

                        similarity_map_list.append(similarity_map.permute(0, 3, 1, 2))
                        if mode == "evaluation":
                            anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
                            anomaly_map_list.append(anomaly_map)

        ###########################  图像Image级部分计算pre与损失  ####################################################
        if args.discriminator_name is not None:
            text_score = image_anomaly_scores
            text_probs = torch.cat(((1-text_score).unsqueeze(-1),
                                    text_score.unsqueeze(-1)), dim=-1)  # 形状 [8, 2]
        else:
            # 计算图像级损失函数
            # image_features[batchsize, dim]  text_features:[n_cls, ]
            text_probs = image_features.unsqueeze(1) @ text_features.permute(0, 2, 1)  # 乘法后的结果是[batch_size, 1, 2]，表示图像与每个文本特征的相似度。
            text_probs = (text_probs[:, 0, ...] / 0.07).softmax(-1)
            text_score = text_probs[:, 1]  # 图像级异常预测概率
            # image_anomaly_scores

        if mode == "evaluation":
            results[cls_name[0]]['pr_sp'].extend(text_score.detach().cpu())
        image_loss = F.cross_entropy(text_probs, label.long().cuda())
        image_loss_list.append(image_loss.item())

        # # Image-level loss
        # text_probs = image_features.unsqueeze(1) @ text_features.permute(0, 2, 1)
        # # text_probs = text_probs[:, 0, ...] / 0.07
        # text_probs = (text_probs / 0.07).softmax(-1)  # size:[batch_size, 1, num_texts]
        # text_score = text_probs[:, 0, 1]  # 图像级异常预测得分
        #
        # image_loss = F.cross_entropy(text_probs[:, 0, ...], label.long().cuda())
        # image_loss_list.append(image_loss.item())
        ######## 损失函数计算 ##########################################
        if mode == "train":
            pass
        else:
            # 四个中间层特征的异常得分mask shape:[4,1,518,518]
            # 若使用MultiFusion则为[1,1,518,518]
            anomaly_map = torch.stack(anomaly_map_list)
            anomaly_map = anomaly_map.sum(dim=0)
            anomaly_map = torch.stack(  # shape:[1,518,518] 像素级异常mask预测
                [torch.from_numpy(gaussian_filter(i, sigma=args.sigma)) for i in anomaly_map.detach().cpu()], dim=0)
            results[cls_name[0]]['anomaly_maps'].append(anomaly_map)
            # visualizer(items['img_path'], anomaly_map.detach().cpu().numpy(), args.image_size, args.save_path, cls_name)

            fig['anomaly_maps'].append(anomaly_map.cpu().squeeze(0).numpy())

        # Compute pixel-level losses
        loss = 0
        Focal = 0
        Dice = 0
        for i in range(len(similarity_map_list)):
            loss += loss_focal(similarity_map_list[i], gt_mask)
            Focal += loss_focal(similarity_map_list[i], gt_mask).item()

            loss += loss_dice(similarity_map_list[i][:, 1, :, :], gt_mask)
            Dice += loss_dice(similarity_map_list[i][:, 1, :, :], gt_mask).item()

            loss += loss_dice(similarity_map_list[i][:, 0, :, :], 1 - gt_mask)
            Dice += loss_dice(similarity_map_list[i][:, 0, :, :], 1 - gt_mask).item()

        loss_list.append(loss.item())

        # L_EMA
        EMA_loss = loss_trip(image_features, text_features[:, 0, :], text_features[:, 1, :],
                             label=label.long().cuda())

        total_loss = loss + EMA_loss + loss_match_abnormal * args.align_lambda + fusion_loss + image_loss

        if mode == "train":
            # Backpropagation
            optimizer_PAD.zero_grad()
            optimizer_adapter.zero_grad()
            optimizer_fusion.zero_grad()
            optimizer_discriminator.zero_grad()
            total_loss.backward()
            optimizer_PAD.step()
            optimizer_adapter.step()
            optimizer_fusion.step()
            optimizer_discriminator.step()


        ############################################# 记录loss ###########################################################
        # Record losses
        loss_record['Focal'].append(Focal)
        loss_record['Dice'].append(Dice)
        loss_record['Align'].append((loss_match_abnormal * args.align_lambda).item())
        loss_record['Image'].append(image_loss.item())
        loss_record['EMA'].append(EMA_loss.item())
        loss_record['Fusion'].append(fusion_loss.item())

        progress_bar.set_postfix({'TotalLoss': f'{total_loss:.4f}',
                                  'Focal': f'{Focal:.4f}',
                                  'Dice': f'{Dice:.4f}',
                                  'EMA': f'{EMA_loss.item():.4f}',
                                  'Align': f'{(loss_match_abnormal * args.align_lambda).item():.5f}',
                                  'Image': f'{image_loss.item():.4f}',
                                  'Fusion': f'{fusion_loss.item():.4f}'
                                  })
        # break

    if mode == "train":
        scheduler_PAD.step()
        scheduler_adapter.step()
        scheduler_fusion.step()
        scheduler_discriminator.step()

    # Logging and result processing
    if mode == "evaluation":
        logger.info(
            'Test Set Total loss:{:.4f}, Focal:{:.4f}, Dice:{:.4f}, EMA:{:.4f}, Align:{:.5f}, Image:{:.4f}, Fusion:{:.4f}'.format(
                np.mean(loss_list),
                np.mean(loss_record['Focal']),
                np.mean(loss_record['Dice']),
                np.mean(loss_record['EMA']),
                np.mean(loss_record['Align']),
                np.mean(loss_record['Image']),
                np.mean(loss_record['Fusion'])
            ))
        if kwargs.get("need_visualization"):
            return results, fig
        else:
            return results
    elif mode == "train":
        logger.info(
            'epoch [{}/{}], Total loss:{:.4f}, Focal:{:.4f}, Dice:{:.4f}, EMA:{:.4f}, Align:{:.5f}, Image:{:.4f}, Fusion:{:.4f}'.format(
                epoch + 1,
                args.epoch,
                np.mean(loss_list[-counter:]),
                np.mean(loss_record['Focal'][-counter:]),
                np.mean(loss_record['Dice'][-counter:]),
                np.mean(loss_record['EMA'][-counter:]),
                np.mean(loss_record['Align'][-counter:]),
                np.mean(loss_record['Image'][-counter:]),
                np.mean(loss_record['Fusion'][-counter:])
            ))
        return None

"""
# Example usage
# For evaluation
train_or_evaluate(model, prompt_learner_PAD, adapter, fusion, device, mode="evaluation", test_data=test_data, args=args)

# For training
train_or_evaluate(model, prompt_learner_PAD, adapter, fusion, device, mode="train", optimizer_PAD=optimizer_PAD,
                  optimizer_adapter=optimizer_adapter, optimizer_fusion=optimizer_fusion, scheduler_PAD=scheduler_PAD,
                  scheduler_adapter=scheduler_adapter, scheduler_fusion=scheduler_fusion,
                  train_dataloader=train_dataloader, epoch_number=epoch_number, args=args)
"""


