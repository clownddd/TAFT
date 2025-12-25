import os
import argparse
import random
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

from CLIP.adapter4_3 import CLIP_Inplanted4_3
from dataset.medical_few import MedDataset
from CLIP.clip import create_model
from CLIP.tokenizer import tokenize
from CLIP.adapter4 import CLIP_Inplanted4
from PIL import Image
from sklearn.metrics import roc_auc_score, precision_recall_curve, pairwise
from loss import FocalLoss, BinaryDiceLoss, SupConLoss, SupConLossImg, AlignLoss
from utils import augment, cos_sim, encode_text_with_prompt_ensemble, writeLog, initParse
from prompt import REAL_NAME

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings

warnings.filterwarnings("ignore")

use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")

CLASS_INDEX = {'Brain': 3, 'Liver': 2, 'Retina_RESC': 1, 'Retina_OCT2017': -1, 'Chest': -2, 'Histopathology': -3}
LOG_PATH = None
RUN_TIME = time.strftime("%Y-%m-%d %H-%M-%S")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = initParse()
    setup_seed(args.seed)

    # fixed feature extractor
    clip_model = create_model(model_name=args.model_name, img_size=args.img_size, device=device,
                              pretrained=args.pretrain, require_pretrained=True)
    clip_model.eval()

    model = CLIP_Inplanted4_3(clip_model=clip_model, features=args.features_list).to(device)
    model.eval()
    if args.use_text:
        ckp_path = os.path.join(args.save_path, f'{args.obj}_ckpt.pth')
        checkpoint = torch.load(ckp_path)
        model.seg_adapters.load_state_dict(checkpoint['seg_adapters'])
        model.det_adapters.load_state_dict(checkpoint['det_adapters'])

    for name, param in model.named_parameters():
        param.requires_grad = True

    # optimizer for only adapters
    seg_optimizer = torch.optim.Adam(list(model.seg_adapters.parameters()), lr=1e-3, betas=(0.5, 0.999))
    det_optimizer = torch.optim.Adam(list(model.det_adapters.parameters()), lr=1e-3, betas=(0.5, 0.999))

    normal_optimizer = torch.optim.Adam(list(model.normal_text_processor.parameters()), betas=(0.5, 0.999), lr=args.learning_rate)
    abnormal_optimizer = torch.optim.Adam(list(model.abnormal_text_processor.parameters()), betas=(0.5, 0.999), lr=args.learning_rate)
    # load test dataset
    kwargs = {'num_workers': 4, 'pin_memory': True} if use_cuda else {}
    test_dataset = MedDataset(args.data_path, args.obj, args.img_size, args.shot, args.iterate)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False, **kwargs)

    # few-shot image augmentation
    augment_abnorm_img, augment_abnorm_mask = augment(test_dataset.fewshot_abnorm_img, test_dataset.fewshot_abnorm_mask)
    augment_normal_img, augment_normal_mask = augment(test_dataset.fewshot_norm_img)

    augment_fewshot_img = torch.cat([augment_abnorm_img, augment_normal_img], dim=0)
    augment_fewshot_mask = torch.cat([augment_abnorm_mask, augment_normal_mask], dim=0)

    augment_fewshot_label = torch.cat(
        [torch.Tensor([1] * len(augment_abnorm_img)), torch.Tensor([0] * len(augment_normal_img))], dim=0)

    train_dataset = torch.utils.data.TensorDataset(augment_fewshot_img, augment_fewshot_mask, augment_fewshot_label)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **kwargs)

    # memory bank construction
    support_dataset = torch.utils.data.TensorDataset(augment_normal_img)
    support_loader = torch.utils.data.DataLoader(support_dataset, batch_size=1, shuffle=True, **kwargs)

    # losses
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    loss_bce = torch.nn.BCEWithLogitsLoss()
    loss_con = SupConLossImg(temperature=0.1, base_temperature=0.1)
    loss_align = AlignLoss()
    # text prompt
    with torch.cuda.amp.autocast(), torch.no_grad():
        nf, af = encode_text_with_prompt_ensemble(clip_model, REAL_NAME[args.obj], device, args.use_desc)

    best_result = 0
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    if args.use_text:
        LOG_PATH = os.path.join(args.save_path, f'{args.obj}_text_log_{RUN_TIME}.txt')
        CKPT_PATH = os.path.join(args.save_path, f'{args.obj}_text_ckpt_{RUN_TIME}.pth')
    else:
        LOG_PATH = os.path.join(args.save_path, f'{args.obj}_log_{RUN_TIME}.txt')
        CKPT_PATH = os.path.join(args.save_path, f'{args.obj}_ckpt_{RUN_TIME}.pth')
    for epoch in range(args.epoch):
        print('epoch ', epoch, ':')
        writeLog(LOG_PATH, 'epoch {} :'.format(epoch), label=True)
        model.train()
        loss_list = []
        pbar = tqdm(train_loader)

        for (image, gt, label) in pbar:

            det_features = []
            for image_support in support_loader:
                # len(support_loader) = 44
                image_support = image_support[0].to(device)
                with torch.no_grad():
                    _, seg_patch_tokens, det_patch_tokens, _, _, _ = model(image_support)
                    # seg_patch_tokens.shape = [1,290,768]
                    seg_patch_tokens = [p[0].contiguous() for p in seg_patch_tokens]
                    # p[0].shape = [290,768]
                    # len(seg_patch_tokens) = 4
                    det_patch_tokens = [p[0].contiguous() for p in det_patch_tokens]
                    det_features.append(det_patch_tokens)
            det_mem_features = [torch.cat([det_features[j][i] for j in range(len(det_features))], dim=0) for i in
                                range(len(det_features[0]))]


            image = image.to(device)
            with torch.cuda.amp.autocast():
                # text prompt
                # with torch.cuda.amp.autocast(), torch.no_grad():
                #    nf, af = encode_text_with_prompt_ensemble(clip_model, REAL_NAME[args.obj], device)
                _, seg_patch_tokens, det_patch_tokens, text_features, normal_f, abnormal_f = model(image, nf, af,
                                                                                                   useProcessor=args.use_text or args.train_img_and_text)

                seg_patch_tokens = [p[:, 1:, :] for p in seg_patch_tokens]
                det_patch_tokens = [p[:, 1:, :] for p in det_patch_tokens]
                # seg_patch_tokens[0].shape = [B,289,768]
                image_label = label.to(device)
                # contrastive loss
                cont_loss = 0
                labels = image_label
                # align loss
                align_loss = 0

                # det loss
                det_loss = 0

                # memory bank loss
                memory_score = get_memory_bank_mask(args, text_features, det_mem_features, det_patch_tokens)
                det_loss += loss_bce(memory_score, image_label)

                for layer in range(len(det_patch_tokens)):
                    det_patch_tokens[layer] = det_patch_tokens[layer] / det_patch_tokens[layer].norm(dim=-1,
                                                                                                     keepdim=True)
                    anomaly_map = (100.0 * det_patch_tokens[layer] @ text_features)
                    model_mask = torch.softmax(anomaly_map, dim=-1)
                    anomaly_map = torch.softmax(anomaly_map, dim=-1)[:, :, 1]
                    # print(anomaly_map.shape) = [B, 289]

                    anomaly_score = torch.mean(anomaly_map, dim=-1)
                    det_loss += loss_bce(anomaly_score, image_label)

                    # cont_loss += loss_con(model_mask.permute(0, 2, 1), labels)
                    if layer == 3:
                        # cont_loss = loss_con(model_mask.permute(0, 2, 1), labels)
                        align_loss = loss_align(det_patch_tokens[layer], normal_f, abnormal_f, labels)
                        pass

                # seg loss
                if CLASS_INDEX[args.obj] > 0:
                    # pixel level
                    seg_loss = 0
                    mask = gt.squeeze(0).to(device)
                    mask[mask > 0.5], mask[mask <= 0.5] = 1, 0
                    for layer in range(len(seg_patch_tokens)):
                        seg_patch_tokens[layer] = seg_patch_tokens[layer] / seg_patch_tokens[layer].norm(dim=-1,
                                                                                                         keepdim=True)
                        anomaly_map = (100.0 * seg_patch_tokens[layer] @ text_features)
                        B, L, C = anomaly_map.shape
                        H = int(np.sqrt(L))
                        anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),
                                                    size=args.img_size, mode='bilinear', align_corners=True)
                        anomaly_map = torch.softmax(anomaly_map, dim=1)
                        seg_loss += loss_focal(anomaly_map, mask)
                        seg_loss += loss_dice(anomaly_map[:, 1, :, :], mask)
                        # cont_loss += loss_con(anomaly_map, labels)
                        if layer == 3:
                            align_loss += loss_align(seg_patch_tokens[layer], normal_f, abnormal_f, labels)

                    loss = seg_loss + det_loss + cont_loss + align_loss
                    loss.requires_grad_(True)
                else:
                    loss = det_loss + cont_loss + align_loss
                    loss.requires_grad_(True)
                if args.train_img_and_text:
                    seg_optimizer.zero_grad()
                    det_optimizer.zero_grad()
                    normal_optimizer.zero_grad()
                    abnormal_optimizer.zero_grad()
                    loss.backward()
                    seg_optimizer.step()
                    det_optimizer.step()
                    normal_optimizer.step()
                    abnormal_optimizer.step()
                else:
                    if args.use_text:
                        normal_optimizer.zero_grad()
                        abnormal_optimizer.zero_grad()
                        loss.backward()
                        normal_optimizer.step()
                        abnormal_optimizer.step()
                    else:
                        seg_optimizer.zero_grad()
                        det_optimizer.zero_grad()
                        loss.backward()
                        seg_optimizer.step()
                        det_optimizer.step()
                loss_list.append(loss.item())
                pbar.set_description("Loss:{}".format(loss.item()))
        print("Loss: ", np.mean(loss_list))
        writeLog(LOG_PATH, "Loss: {}".format(np.mean(loss_list)))
        seg_features = []
        det_features = []
        for image in support_loader:
            # len(support_loader) = 44
            image = image[0].to(device)
            with torch.no_grad():
                _, seg_patch_tokens, det_patch_tokens, _, _, _ = model(image)
                # seg_patch_tokens.shape = [1,290,768]
                seg_patch_tokens = [p[0].contiguous() for p in seg_patch_tokens]
                # p[0].shape = [290,768]
                # len(seg_patch_tokens) = 4
                det_patch_tokens = [p[0].contiguous() for p in det_patch_tokens]
                seg_features.append(seg_patch_tokens)
                det_features.append(det_patch_tokens)
        seg_mem_features = [torch.cat([seg_features[j][i] for j in range(len(seg_features))], dim=0) for i in
                            range(len(seg_features[0]))]
        # len(seg_features) = 44
        # len(seg_mem_features) = 4
        # seg_mem_features[0].shape = [12760,768]  44 * 290

        det_mem_features = [torch.cat([det_features[j][i] for j in range(len(det_features))], dim=0) for i in
                            range(len(det_features[0]))]

        # print("Train Acc:\n")
        # writeLog(LOG_PATH, "Train Acc:")
        # test(args, model, train_loader, nf, af, seg_mem_features, det_mem_features, LOG_PATH, True, True)
        print("Test Acc:\n")
        writeLog(LOG_PATH, "Test Acc:")
        result = test(args, model, test_loader, nf, af, seg_mem_features, det_mem_features, LOG_PATH, use_text=args.use_text or args.train_img_and_text)

        if result > best_result:
            best_result = result
            print("Best result\n")
            writeLog(LOG_PATH, "Best result")
            if args.save_model == 1:
                # if args.use_text or args.train_img_and_text:
                #     ckp_path = os.path.join(args.save_path, f'{args.obj}_text.pth')
                # else:
                #       ckp_path = os.path.join(args.save_path, CKPT_PATH)
                ckp_path = CKPT_PATH
                torch.save({'seg_adapters': model.seg_adapters.state_dict(),
                            'det_adapters': model.det_adapters.state_dict(),
                            'normal': model.normal_text_processor.state_dict(),
                            'abnormal': model.abnormal_text_processor.state_dict()},
                           ckp_path)

def get_memory_bank_mask(args, text_features, mem_features, model_features):
    memory_scores = []
    B = model_features[0].shape[0]
    for index in range(B):
        anomaly_maps_few_shot = []
        for idx, p in enumerate(model_features):
            mem_bank = mem_features[idx] @ text_features
            p = p[index] @ text_features
            cos = cos_sim(mem_bank, p)
            height = int(np.sqrt(cos.shape[1]))
            anomaly_map_few_shot = torch.min((1 - cos), 0)[0].reshape(1, 1, height, height)
            anomaly_map_few_shot = F.interpolate(torch.tensor(anomaly_map_few_shot),
                                                 size=args.img_size, mode='bilinear', align_corners=True)
            anomaly_maps_few_shot.append(anomaly_map_few_shot[0])
        anomaly_maps_few_shot = torch.stack(anomaly_maps_few_shot, dim=0)
        anomaly_maps_few_shot = torch.sum(anomaly_maps_few_shot, dim=0)
        score = anomaly_maps_few_shot.mean()
        memory_scores.append(score)
    memory_scores = torch.stack(memory_scores, dim=0)
    return memory_scores



def test(args, model, test_loader, nf, af, seg_mem_features, det_mem_features, log_path, use_text=False, train=False):
    gt_list = []
    gt_mask_list = []

    det_image_scores_zero = []
    det_image_scores_few = []

    seg_score_map_zero = []
    seg_score_map_few = []
    model.eval()
    for (image, y, mask) in tqdm(test_loader):
        if train:
            t = y
            y = mask
            mask = t
        image = image.to(device)
        mask[mask > 0.5], mask[mask <= 0.5] = 1, 0

        with torch.no_grad(), torch.cuda.amp.autocast():
            _, seg_patch_tokens, det_patch_tokens, text_features, _, _ = model(image, nf, af, use_text)
            seg_patch_tokens = [p[0, 1:, :] for p in seg_patch_tokens]
            det_patch_tokens = [p[0, 1:, :] for p in det_patch_tokens]

            if CLASS_INDEX[args.obj] > 0:

                # few-shot, seg head
                anomaly_maps_few_shot = []
                for idx, p in enumerate(seg_patch_tokens):
                    # seg_mem_features[idx].shape = [12760,768]
                    # p.shape = [289, 768]
                    # mem_bank = seg_mem_features[idx] @ text_features
                    # mem_bank.shape = [12760, 2]
                    # p = p @ text_features
                    # p.shape = [289,2]
                    cos = cos_sim(seg_mem_features[idx], p)
                    # cos = cos_sim(mem_bank, p)
                    # cos.shape = [12760, 289]
                    height = int(np.sqrt(cos.shape[1]))


                    anomaly_map_few_shot = torch.min((1 - cos), 0)[0].reshape(1, 1, height, height)
                    # print(anomaly_map_few_shot.shape) = [1,1,17,17]
                    anomaly_map_few_shot = F.interpolate(torch.tensor(anomaly_map_few_shot),
                                                         size=args.img_size, mode='bilinear', align_corners=True)
                    # print(anomaly_map_few_shot.shape) = [1,1,240,240]
                    anomaly_maps_few_shot.append(anomaly_map_few_shot[0].cpu().numpy())
                score_map_few = np.sum(anomaly_maps_few_shot, axis=0)
                seg_score_map_few.append(score_map_few)

                # zero-shot, seg head
                anomaly_maps = []
                for layer in range(len(seg_patch_tokens)):
                    seg_patch_tokens[layer] /= seg_patch_tokens[layer].norm(dim=-1, keepdim=True)
                    anomaly_map = (100.0 * seg_patch_tokens[layer] @ text_features).unsqueeze(0)
                    # seg_patch_tokens[layer].shape = [289, 768]
                    # text_features.shape = [768, 2]
                    B, L, C = anomaly_map.shape
                    H = int(np.sqrt(L))
                    anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),
                                                size=args.img_size, mode='bilinear', align_corners=True)
                    anomaly_map = torch.softmax(anomaly_map, dim=1)[:, 1, :, :]
                    anomaly_maps.append(anomaly_map.cpu().numpy())
                score_map_zero = np.sum(anomaly_maps, axis=0)
                seg_score_map_zero.append(score_map_zero)



            else:
                # few-shot, det head
                anomaly_maps_few_shot = []
                for idx, p in enumerate(det_patch_tokens):
                    mem_bank = det_mem_features[idx] @ text_features
                    p = p @ text_features
                    cos = cos_sim(mem_bank, p)
                    # mem_bank.shape = [12760, 2]
                    # p.shape = [289, 2]
                    # cos.shape = [12760, 289]
                    # cos = cos_sim(det_mem_features[idx], p)
                    height = int(np.sqrt(cos.shape[1]))
                    anomaly_map_few_shot = torch.min((1 - cos), 0)[0].reshape(1, 1, height, height)
                    anomaly_map_few_shot = F.interpolate(torch.tensor(anomaly_map_few_shot),
                                                         size=args.img_size, mode='bilinear', align_corners=True)
                    anomaly_maps_few_shot.append(anomaly_map_few_shot[0].cpu().numpy())
                anomaly_map_few_shot = np.sum(anomaly_maps_few_shot, axis=0)
                score_few_det = anomaly_map_few_shot.mean()
                det_image_scores_few.append(score_few_det)

                # zero-shot, det head
                anomaly_score = 0
                for layer in range(len(det_patch_tokens)):
                    det_patch_tokens[layer] /= det_patch_tokens[layer].norm(dim=-1, keepdim=True)
                    anomaly_map = (100.0 * det_patch_tokens[layer] @ text_features).unsqueeze(0)
                    anomaly_map = torch.softmax(anomaly_map, dim=-1)[:, :, 1]
                    anomaly_score += anomaly_map.mean()
                det_image_scores_zero.append(anomaly_score.cpu().numpy())

            gt_mask_list.append(mask.squeeze().cpu().detach().numpy())
            gt_list.extend(y.cpu().detach().numpy())

    gt_list = np.array(gt_list)
    gt_mask_list = np.asarray(gt_mask_list)
    gt_mask_list = (gt_mask_list > 0).astype(np.int_)

    if CLASS_INDEX[args.obj] > 0:

        seg_score_map_zero = np.array(seg_score_map_zero)
        seg_score_map_few = np.array(seg_score_map_few)

        seg_score_map_zero = (seg_score_map_zero - seg_score_map_zero.min()) / (
                seg_score_map_zero.max() - seg_score_map_zero.min())
        seg_score_map_few = (seg_score_map_few - seg_score_map_few.min()) / (
                seg_score_map_few.max() - seg_score_map_few.min())

        segment_scores = 0.5 * seg_score_map_zero + 0.5 * seg_score_map_few
        seg_roc_auc = roc_auc_score(gt_mask_list.flatten(), segment_scores.flatten())
        print(f'{args.obj} pAUC : {round(seg_roc_auc, 4)}')

        segment_scores_flatten = segment_scores.reshape(segment_scores.shape[0], -1)
        roc_auc_im = roc_auc_score(gt_list, np.max(segment_scores_flatten, axis=1))
        print(f'{args.obj} AUC : {round(roc_auc_im, 4)}')
        writeLog(log_path, f'{args.obj} pAUC : {round(seg_roc_auc, 4)}')
        writeLog(log_path, f'{args.obj} AUC : {round(roc_auc_im, 4)}')
        return seg_roc_auc + roc_auc_im

    else:

        det_image_scores_zero = np.array(det_image_scores_zero)
        det_image_scores_few = np.array(det_image_scores_few)

        det_image_scores_zero = (det_image_scores_zero - det_image_scores_zero.min()) / (
                det_image_scores_zero.max() - det_image_scores_zero.min())
        det_image_scores_few = (det_image_scores_few - det_image_scores_few.min()) / (
                det_image_scores_few.max() - det_image_scores_few.min())

        image_scores = 0.5 * det_image_scores_zero + 0.5 * det_image_scores_few
        img_roc_auc_det = roc_auc_score(gt_list, image_scores)
        print(f'{args.obj} AUC : {round(img_roc_auc_det, 4)}')
        writeLog(log_path, f'{args.obj} AUC : {round(img_roc_auc_det, 4)}')
        return img_roc_auc_det


if __name__ == '__main__':
    main()
