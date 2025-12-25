import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
import kornia as K
from PIL import Image
from CLIP.tokenizer import tokenize


def encode_text_with_prompt_ensemble(model, obj, device, use_desc=None):
    if use_desc is None:
        return encode_text_with_prompt_ensemble_origin(model, obj, device)
    elif use_desc == 'DESC':
        return encode_text_with_prompt_ensemble_with_description(model, obj, device)
    return encode_text_with_prompt_ensemble_with_description_prefix(model, obj, device)


def encode_text_with_prompt_ensemble_origin(model, obj, device):
    prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw', '{} without defect',
                     '{} without damage']
    prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
    prompt_state = [prompt_normal, prompt_abnormal]
    prompt_templates = ['a bad photo of a {}.', 'a low resolution photo of the {}.', 'a bad photo of the {}.',
                        'a cropped photo of the {}.', 'a bright photo of a {}.', 'a dark photo of the {}.',
                        'a photo of my {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.',
                        'a black and white photo of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.',
                        'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.',
                        'a good photo of the {}.', 'a photo of one {}.', 'a close-up photo of the {}.',
                        'a photo of a {}.', 'a low resolution photo of a {}.', 'a photo of a large {}.',
                        'a blurry photo of a {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.',
                        'a photo of the small {}.', 'a photo of the large {}.', 'a black and white photo of a {}.',
                        'a dark photo of a {}.', 'a photo of a cool {}.', 'a photo of a small {}.',
                        'there is a {} in the scene.', 'there is the {} in the scene.', 'this is a {} in the scene.',
                        'this is the {} in the scene.', 'this is one {} in the scene.']
    random.shuffle(prompt_templates)
    text_features = []
    for i in range(len(prompt_state)):
        prompted_state = [state.format(obj) for state in prompt_state[i]]
        prompted_sentence = []
        for s in prompted_state:
            for template in prompt_templates:
                prompted_sentence.append(template.format(s))
        prompted_sentence = tokenize(prompted_sentence).to(device)
        class_embeddings = model.encode_text(prompted_sentence)
        # class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        # class_embedding = class_embeddings.mean(dim=0)
        # class_embedding /= class_embedding.norm()
        text_features.append(class_embeddings)
    # text_features = torch.stack(text_features, dim=1).to(device)
    return text_features[0].to(device), text_features[1].to(device)


def encode_text_with_prompt_ensemble_with_description(model, obj, device):
    prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw', '{} without defect',
                     '{} without damage']
    prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
    prompt_state = [prompt_normal, prompt_abnormal]
    prompt_templates_normal = ['a bad photo of a {}.', 'a low resolution photo of the {}.', 'a bad photo of the {}.',
                               'a cropped photo of the {}.', 'a bright photo of a {}.', 'a dark photo of the {}.',
                               'a photo of my {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.',
                               'a black and white photo of the {}.', 'a bright photo of the {}.',
                               'a cropped photo of a {}.',
                               'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.',
                               'a good photo of the {}.', 'a photo of one {}.', 'a close-up photo of the {}.',
                               'a photo of a {}.', 'a low resolution photo of a {}.', 'a photo of a large {}.',
                               'a blurry photo of a {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.',
                               'a photo of the small {}.', 'a photo of the large {}.',
                               'a black and white photo of a {}.',
                               'a dark photo of a {}.', 'a photo of a cool {}.', 'a photo of a small {}.',
                               'there is a {} in the scene.', 'there is the {} in the scene.',
                               'this is a {} in the scene.',
                               'this is the {} in the scene.', 'this is one {} in the scene.']
    prompt_templates_abnormal = [
        'a bad photo of a large anomaly in the top-left region of the {}.',
        'a low resolution photo of a small anomaly in the top-middle region of the {}.',
        'a bad photo of a medium-sized anomaly in the top-right region of the {}.',
        'a cropped photo of an anomaly in the middle-left region of the {}.',
        'a bright photo of a large anomaly in the center region of the {}.',
        'a dark photo of a small anomaly in the middle-right region of the {}.',
        'a photo of my anomaly in the bottom-left region of the {}.',
        'a photo of the cool anomaly in the bottom-middle region of the {}.',
        'a close-up photo of a medium-sized anomaly in the bottom-right region of the {}.',
        'a black and white photo of a small anomaly in the top-left region of the {}.',
        'a bright photo of a large anomaly in the top-middle region of the {}.',
        'a cropped photo of a medium-sized anomaly in the top-right region of the {}.',
        'a jpeg corrupted photo of an anomaly in the middle-left region of the {}.',
        'a blurry photo of the anomaly in the center region of the {}.',
        'a photo of the anomaly in the middle-right region of the {}.',
        'a good photo of a small anomaly in the bottom-left region of the {}.',
        'a photo of one anomaly in the bottom-middle region of the {}.',
        'a close-up photo of a large anomaly in the bottom-right region of the {}.',
        'a photo of an anomaly spanning the top-left and center regions of the {}.',
        'a low resolution photo of a medium-sized anomaly in the bottom-left region of the {}.',
        'a photo of a large anomaly spanning the center and middle-left regions of the {}.',
        'a blurry photo of a small anomaly in the bottom-right region of the {}.',
        'a jpeg corrupted photo of the anomaly in the middle-right region of the {}.',
        'a good photo of a medium-sized anomaly in the top-right region of the {}.',
        'a photo of the small anomaly in the top-middle region of the {}.',
        'a photo of the large anomaly in the center region of the {}.',
        'a black and white photo of a large anomaly in the top-left region of the {}.',
        'a dark photo of a medium-sized anomaly in the middle-left region of the {}.',
        'a photo of a cool anomaly in the bottom-middle region of the {}.',
        'a photo of a small anomaly in the bottom-right region of the {}.',
        'there is a large anomaly in the top-left region of the {}.',
        'there is the small anomaly in the bottom-middle region of the {}.',
        'this is a medium-sized anomaly in the center region of the {}.',
        'this is the anomaly in the middle-right region of the {}.',
        'this is one anomaly in the bottom-left region of the {}.'
    ]
    # print(prompt_templates_abnormal)
    prompt_templates = [prompt_templates_normal, prompt_templates_abnormal]
    text_features = []
    for i in range(len(prompt_state)):
        prompted_state = [state.format(obj) for state in prompt_state[i]]
        prompted_sentence = []
        for s in prompted_state:
            for template in prompt_templates[i]:
                prompted_sentence.append(template.format(s))
        prompted_sentence = tokenize(prompted_sentence).to(device)
        class_embeddings = model.encode_text(prompted_sentence)
        # class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        # class_embedding = class_embeddings.mean(dim=0)
        # class_embedding /= class_embedding.norm()
        text_features.append(class_embeddings)
    # text_features = torch.stack(text_features, dim=1).to(device)
    return text_features[0].to(device), text_features[1].to(device)


def encode_text_with_prompt_ensemble_with_description_prefix(model, obj, device):
    prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw', '{} without defect',
                     '{} without damage']
    prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
    prompt_state = [prompt_normal, prompt_abnormal]
    prompt_templates_normal = ['a bad photo of a {}.', 'a low resolution photo of the {}.', 'a bad photo of the {}.',
                               'a cropped photo of the {}.', 'a bright photo of a {}.', 'a dark photo of the {}.',
                               'a photo of my {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.',
                               'a black and white photo of the {}.', 'a bright photo of the {}.',
                               'a cropped photo of a {}.',
                               'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.',
                               'a good photo of the {}.', 'a photo of one {}.', 'a close-up photo of the {}.',
                               'a photo of a {}.', 'a low resolution photo of a {}.', 'a photo of a large {}.',
                               'a blurry photo of a {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.',
                               'a photo of the small {}.', 'a photo of the large {}.',
                               'a black and white photo of a {}.',
                               'a dark photo of a {}.', 'a photo of a cool {}.', 'a photo of a small {}.',
                               'there is a {} in the scene.', 'there is the {} in the scene.',
                               'this is a {} in the scene.',
                               'this is the {} in the scene.', 'this is one {} in the scene.']
    prompt_templates_abnormal = [
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a bad photo of a large anomaly in the top-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a low resolution photo of a small anomaly in the top-middle region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a bad photo of a medium-sized anomaly in the top-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a cropped photo of an anomaly in the middle-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a bright photo of a large anomaly in the center region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a dark photo of a small anomaly in the middle-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of my anomaly in the bottom-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of the cool anomaly in the bottom-middle region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a close-up photo of a medium-sized anomaly in the bottom-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a black and white photo of a small anomaly in the top-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a bright photo of a large anomaly in the top-middle region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a cropped photo of a medium-sized anomaly in the top-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a jpeg corrupted photo of an anomaly in the middle-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a blurry photo of the anomaly in the center region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of the anomaly in the middle-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a good photo of a small anomaly in the bottom-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of one anomaly in the bottom-middle region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a close-up photo of a large anomaly in the bottom-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of an anomaly spanning the top-left and center regions of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a low resolution photo of a medium-sized anomaly in the bottom-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of a large anomaly spanning the center and middle-left regions of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a blurry photo of a small anomaly in the bottom-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a jpeg corrupted photo of the anomaly in the middle-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a good photo of a medium-sized anomaly in the top-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of the small anomaly in the top-middle region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of the large anomaly in the center region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a black and white photo of a large anomaly in the top-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a dark photo of a medium-sized anomaly in the middle-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of a cool anomaly in the bottom-middle region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. Here is a photo of a small anomaly in the bottom-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. There is a large anomaly in the top-left region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. There is the small anomaly in the bottom-middle region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. This is a medium-sized anomaly in the center region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. This is the anomaly in the middle-right region of the {}.',
        'The image is divided into 9 sections, and the anomaly might appear in one of these areas. The anomaly size can be large, medium, or small. This is one anomaly in the bottom-left region of the {}.'
    ]
    prompt_templates = [prompt_templates_normal, prompt_templates_abnormal]
    text_features = []
    for i in range(len(prompt_state)):
        prompted_state = [state.format(obj) for state in prompt_state[i]]
        prompted_sentence = []
        for s in prompted_state:
            for template in prompt_templates[i]:
                prompted_sentence.append(template.format(s))
        prompted_sentence = tokenize(prompted_sentence).to(device)
        class_embeddings = model.encode_text(prompted_sentence)
        # class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        # class_embedding = class_embeddings.mean(dim=0)
        # class_embedding /= class_embedding.norm()
        text_features.append(class_embeddings)
    # text_features = torch.stack(text_features, dim=1).to(device)
    return text_features[0].to(device), text_features[1].to(device)


def cos_sim(a, b, eps=1e-8):
    a_n, b_n = a.norm(dim=1)[:, None], b.norm(dim=1)[:, None]
    a_norm = a / torch.clamp(a_n, min=eps)
    b_norm = b / torch.clamp(b_n, min=eps)
    sim_mt = torch.mm(a_norm, b_norm.transpose(0, 1))
    return sim_mt


def get_rot_mat(theta):
    theta = torch.tensor(theta)
    return torch.tensor([[torch.cos(theta), -torch.sin(theta), 0],
                         [torch.sin(theta), torch.cos(theta), 0]])


def get_translation_mat(a, b):
    return torch.tensor([[1, 0, a],
                         [0, 1, b]])


def rot_img(x, theta):
    dtype = torch.FloatTensor
    rot_mat = get_rot_mat(theta)[None, ...].type(dtype).repeat(x.shape[0], 1, 1)
    grid = F.affine_grid(rot_mat, x.size()).type(dtype)
    x = F.grid_sample(x, grid, padding_mode="reflection")
    return x


def translation_img(x, a, b):
    dtype = torch.FloatTensor
    rot_mat = get_translation_mat(a, b)[None, ...].type(dtype).repeat(x.shape[0], 1, 1)
    grid = F.affine_grid(rot_mat, x.size()).type(dtype)
    x = F.grid_sample(x, grid, padding_mode="reflection")
    return x


def hflip_img(x):
    x = K.geometry.transform.hflip(x)
    return x


def vflip_img(x):
    x = K.geometry.transform.vflip(x)
    return x


def rot90_img(x, k):
    # k is 0,1,2,3
    degreesarr = [0., 90., 180., 270., 360]
    degrees = torch.tensor(degreesarr[k])
    x = K.geometry.transform.rotate(x, angle=degrees, padding_mode='reflection')
    return x


def augment(fewshot_img, fewshot_mask=None):
    augment_fewshot_img = fewshot_img
    angle_list = [-np.pi / 8, -np.pi / 16, np.pi / 16, np.pi / 8]
    # angle_list = [-np.pi / 8, np.pi / 8]
    trans_list = [(0.1, 0.1), (-0.1, 0.1), (-0.1, -0.1), (0.1, -0.1)]
    # trans_list = [(0.1, 0.1), (0.1, -0.1)]

    if fewshot_mask is not None:
        augment_fewshot_mask = fewshot_mask

        # rotate img
        for angle in angle_list:
            rotate_img = rot_img(fewshot_img, angle)
            augment_fewshot_img = torch.cat([augment_fewshot_img, rotate_img], dim=0)

            rotate_mask = rot_img(fewshot_mask, angle)
            augment_fewshot_mask = torch.cat([augment_fewshot_mask, rotate_mask], dim=0)
        # translate img
        for a, b in trans_list:
            trans_img = translation_img(fewshot_img, a, b)
            augment_fewshot_img = torch.cat([augment_fewshot_img, trans_img], dim=0)

            trans_mask = translation_img(fewshot_mask, a, b)
            augment_fewshot_mask = torch.cat([augment_fewshot_mask, trans_mask], dim=0)

        # hflip img
        flipped_img = hflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)
        flipped_mask = hflip_img(fewshot_mask)
        augment_fewshot_mask = torch.cat([augment_fewshot_mask, flipped_mask], dim=0)

        # vflip img
        flipped_img = vflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)

        flipped_mask = vflip_img(fewshot_mask)
        augment_fewshot_mask = torch.cat([augment_fewshot_mask, flipped_mask], dim=0)

    else:
        # rotate img
        for angle in angle_list:
            rotate_img = rot_img(fewshot_img, angle)
            augment_fewshot_img = torch.cat([augment_fewshot_img, rotate_img], dim=0)

        # translate img
        for a, b in trans_list:
            trans_img = translation_img(fewshot_img, a, b)
            augment_fewshot_img = torch.cat([augment_fewshot_img, trans_img], dim=0)

        # hflip img
        flipped_img = hflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)

        # vflip img
        flipped_img = vflip_img(fewshot_img)
        augment_fewshot_img = torch.cat([augment_fewshot_img, flipped_img], dim=0)

        B, _, H, W = augment_fewshot_img.shape
        augment_fewshot_mask = torch.zeros([B, 1, H, W])

    return augment_fewshot_img, augment_fewshot_mask


def writeLog(log_path, info, label=False):
    with open(log_path, 'a', encoding="utf-8") as f:
        if label:
            f.write(f"{info}\n")
        else:
            f.write(f"\t{info}\n")


def initParse():
    parser = argparse.ArgumentParser(description='Testing')
    parser.add_argument('--model_name', type=str, default='ViT-L-14-336', help="ViT-B-16-plus-240, ViT-L-14-336")
    parser.add_argument('--pretrain', type=str, default='openai', help="laion400m, openai")
    parser.add_argument('--obj', type=str, default='Liver')
    parser.add_argument('--data_path', type=str, default='./data/')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--save_model', type=int, default=1)
    parser.add_argument('--save_path', type=str, default='./ckpt/few_4_1/')
    parser.add_argument('--img_size', type=int, default=240)
    parser.add_argument("--epoch", type=int, default=50, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="learning rate")
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument('--seed', type=int, default=111)
    parser.add_argument('--shot', type=int, default=4)
    parser.add_argument('--iterate', type=int, default=0)
    parser.add_argument('--use_text', action='store_true', default=False)
    parser.add_argument('--use_desc', type=str, default=None)
    parser.add_argument('--train_img_and_text', action='store_true', default=False)

    args = parser.parse_args()
    return args