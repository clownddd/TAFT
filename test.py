import datetime
import os.path
import time

import numpy as np
import torch
from torch import Tensor, nn

from CLIP.adapter import CLIP_Inplanted
from CLIP.clip import create_model
from CLIP.model import CLIPVisionCfg
from CLIP.tokenizer import tokenize
from torch.nn import functional as F

from CLIP.transformer import VisionTransformer, Transformer, ResidualAttentionBlock
from loss import FocalLoss, BinaryDiceLoss
from utils import writeLog

use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")


def encode_text_with_prompt_ensemble(model, obj, device):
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

    text_features = []
    for i in range(len(prompt_state)):
        prompted_state = [state.format(obj) for state in prompt_state[i]]
        prompted_sentence = []
        for s in prompted_state:
            for template in prompt_templates:
                prompted_sentence.append(template.format(s))
        prompted_sentence = tokenize(prompted_sentence).to(device)
        class_embeddings = model.encode_text(prompted_sentence)
        class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        class_embedding = class_embeddings.mean(dim=0)
        class_embedding /= class_embedding.norm()
        text_features.append(class_embedding)
    text_features = torch.stack(text_features, dim=1).to(device)
    return text_features


# encode_text_with_prompt_ensemble(None,None,None)


def testTrans():
    class QuickGELU(nn.Module):
        # NOTE This is slower than nn.GELU or nn.SiLU and uses more GPU memory
        def forward(self, x: torch.Tensor):
            return x * torch.sigmoid(1.702 * x)

    class LayerNormFp32(nn.LayerNorm):
        """Subclass torch's LayerNorm to handle fp16 (by casting to float32 and back)."""

        def forward(self, x: torch.Tensor):
            orig_type = x.dtype
            x = F.layer_norm(x.to(torch.float32), self.normalized_shape, self.weight, self.bias, self.eps)
            return x.to(orig_type)

    prompted_sentence = ['a photo of cat', 'de', 'desa', 'desa']
    text = tokenize(prompted_sentence).to(device)
    transformer = Transformer(
        width=768,
        layers=12,
        heads=12,
        ls_init_value=None,
        act_layer=QuickGELU,
        norm_layer=LayerNormFp32,
    ).to(device)
    vocab_size = 49408
    width = 768
    num_pos = 77
    output_dim = 768
    token_embedding = nn.Embedding(vocab_size, width).to(device)
    cast_dtype = transformer.get_cast_dtype()
    positional_embedding = nn.Parameter(torch.empty(num_pos, width)).to(device)
    ln_final = LayerNormFp32(width).to(device)
    text_projection = nn.Parameter(torch.empty(width, output_dim)).to(device)
    normalize = False

    x = token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]

    x = x + positional_embedding.to(cast_dtype)
    x = x.permute(1, 0, 2)  # NLD -> LND
    x, attn, tokens = transformer(x)
    x = x.permute(1, 0, 2)  # LND -> NLD

    x = ln_final(x)  # [batch_size, n_ctx, transformer.width]
    # take features from the eot embedding (eot_token is the highest number in each sequence)
    x = x[torch.arange(x.shape[0]), text.argmax(dim=-1)] @ text_projection
    return F.normalize(x, dim=-1) if normalize else x


def test():
    clip_model = create_model(model_name='ViT-L-14-336', img_size=240, device=device, pretrained='openai',
                              require_pretrained=True)
    clip_model.eval()
    for name, param in clip_model.named_parameters():
        param.requires_grad = False

    f = encode_text_with_prompt_ensemble(model=clip_model, obj="Brain", device=device)

    print(f.shape)
    img = np.random.randint(0, 255, [1, 3, 240, 240])
    img = Tensor(img).to(device)
    print(img.shape)
    x = clip_model.visual.conv1(img)
    print(x.shape)
    x = x.reshape(x.shape[0], x.shape[1], -1)
    print(x.shape)
    x = x.permute(0, 2, 1)
    print(x.shape)
    y = clip_model.visual.class_embedding.to(x.dtype)
    print(y.shape)
    z = torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
    print(z.shape)


def testImgF():
    clip_model = create_model(model_name='ViT-L-14-336', img_size=240, device=device, pretrained='openai',
                              require_pretrained=True)
    clip_model.eval()
    for name, param in clip_model.named_parameters():
        param.requires_grad = False

    model = CLIP_Inplanted(clip_model=clip_model, features=[6, 12, 18, 24]).to(device)
    model.eval()
    for name, param in model.named_parameters():
        param.requires_grad = False
    with torch.no_grad():
        image = Tensor(np.random.random([1, 3, 240, 240])).to(device)
        _, seg_patch_tokens, det_patch_tokens,_ = model(image)
        seg_patch_tokens = [p.shape for p in seg_patch_tokens]
        det_patch_tokens = [p.shape for p in det_patch_tokens]
        print(seg_patch_tokens)
        print(det_patch_tokens)


# y = Tensor(np.random.random([1024])).to(device)
# print(y.shape)
# z = Tensor(np.random.random([1, 1, 1024])).to(device)
# print(z.shape)
# p = y + z
# print(p.shape)
# x = Tensor(np.random.random([1, 289, 1024])).to(device)
# x = torch.cat([p,x],dim=1)
# print(x.shape)


# x = Tensor(np.random.random([1, 768])).to(device)
# y = Tensor(np.random.random([1, 768])).to(device)
# x /= x.norm(dim=-1, keepdim=True)
# print(x.shape)
# x = x.mean(dim=0)
# print(x.shape)
# test()
# testImgF()
def testImgMask():
    x = Tensor(np.random.random([3, 290, 768])).to(device)
    y = Tensor(np.random.random([768, 2])).to(device)
    a = [x, x, x, x]
    a = [p[:, 1:, :] for p in a]
    b = [p.shape for p in a]
    print(b)
    det_patch_tokens = a
    for layer in range(len(det_patch_tokens)):
        det_patch_tokens[layer] = det_patch_tokens[layer] / det_patch_tokens[layer].norm(dim=-1, keepdim=True)
        print(det_patch_tokens[layer].shape)
        anomaly_map = (100.0 * det_patch_tokens[layer] @ y)
        print(anomaly_map.shape)
        anomaly_map = torch.softmax(anomaly_map, dim=-1)[:, :, 1]
        print(anomaly_map.shape)
        anomaly_score = torch.mean(anomaly_map, dim=-1)
        print(anomaly_score)

    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    mask = Tensor(np.random.random([3, 240, 240])).to(device)
    seg_patch_tokens = det_patch_tokens
    for layer in range(len(seg_patch_tokens)):
        seg_patch_tokens[layer] = seg_patch_tokens[layer] / seg_patch_tokens[layer].norm(dim=-1, keepdim=True)
        # print(seg_patch_tokens[layer].shape, text_feature_list[seg_idx].shape) # torch.Size([289, 768]) torch.Size([768, 2])
        anomaly_map = (100.0 * seg_patch_tokens[layer] @ y)
        B, L, C = anomaly_map.shape
        H = int(np.sqrt(L))
        anomaly_map = F.interpolate(anomaly_map.permute(0, 2, 1).view(B, 2, H, H),
                                    size=240, mode='bilinear', align_corners=True)
        anomaly_map = torch.softmax(anomaly_map, dim=1)
        print(anomaly_map.shape)
        loss = loss_focal(anomaly_map, mask)
        print(loss.item())
        loss += loss_dice(anomaly_map[:, 1, :, :], mask)
        print(loss.item())
        mmm = anomaly_map[:, 1, :, :]
        print(mmm.shape)


# testImgMask()

from dataset.medical_zero import MedTrainDataset
from dataset.medical_few import MedDataset


def testDataSet():
    data = MedDataset(dataset_path="E:\python\deep\MVFA-AD-main\data", class_name="Liver")
    data_loader = torch.utils.data.DataLoader(data, batch_size=1, shuffle=False)
    for x, y, mask in data_loader:
        print(x.shape)
        print(y.squeeze(0).to(device))
        print(mask.squeeze(0).shape)
        break


# testDataSet()
# testImgMask()
def testTokenizer():
    from CLIP.tokenizer import tokenize
    prompted_sentence = tokenize(["de"])
    print(prompted_sentence.shape)


# # testTokenizer()
# s = time.strftime("%Y-%m-%d %H-%M-%S")
# path = os.path.join("./",f'{s}_log.txt')
# print(os.path.exists(path))
# writeLog(path,"泥嚎")
# writeLog(path,"de")

class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""

    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, img_feature, normal_text, abnormal_feature, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        # img_feature -> [B,269,768]
        # normal_feature -> [768]
        # abnormal_feature -> [768]
        img_feature = img_feature.unsqueeze(0)
        B, C, H = img_feature.size()
        # img_feature - >[1,1,768]
        img_feature = torch.mean(img_feature, dim=1, keepdim=True)
        # normal_text -> [1,1,768]
        normal_text = normal_text.unsqueeze(0).unsqueeze(0)
        abnormal_feature = abnormal_feature.unsqueeze(0).unsqueeze(0)

        features = torch.cat([img_feature, normal_text, abnormal_feature], dim=0)
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))
        print(features.dtype)
        print(labels.dtype)
        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point.
        # Edge case e.g.:-
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan]
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


def testCons():
    # x = torch.randn(3)
    # print(x)
    # x = x.unsqueeze(0).unsqueeze(0)
    # print("x.shape: {}  ==x:{}".format(x.shape, x))
    # y = torch.randn([1, 1, 3])
    # print("y.shape: {}  ==y:{}".format(y.shape, y))
    # m = torch.randn([1, 269, 3])
    # m = torch.mean(m, dim=1, keepdim=True)
    # print("m.shape: {}  ==m:{}".format(m.shape, m))
    # features = torch.cat([m, x, y], dim=0)
    # print("z.shape: {}  ==z:{}".format(features.shape, features))
    img_feature = torch.randn([289, 768])
    x = torch.randn(768)
    y = torch.randn(768)

    labels = torch.tensor([0, 0, 1])  # 假设的标签

    # 初始化损失函数
    temperature = 0.5
    loss_fn = SupConLoss(temperature=temperature)

    # 计算损失
    loss = loss_fn(img_feature, x, y, labels=labels)

    # 打印损失值
    print(loss.item())


def testWindClip():
    visual_features = [torch.randn([289, 768]) for i in range(4)]
    text_features = torch.randn([2, 768])
    N = visual_features[0].shape[0]
    masks = [1, 2, 3, 4]
    grid_size = [224, 224]
    scale_anomaly_scores = []
    token_anomaly_scores = torch.zeros((N, grid_size[0] * grid_size[1]))
    token_weights = torch.zeros((N, grid_size[0] * grid_size[1]))
    for indx, (features, mask) in enumerate(zip(visual_features, masks)):
        normality_and_abnormality_score = (100.0 * features @ text_features.T).softmax(dim=-1)
        normality_score = normality_and_abnormality_score[:, 0]
        abnormality_score = normality_and_abnormality_score[:, 1]
        normality_score = normality_score.cpu()

        # mask = mask.reshape(-1)
        cur_token_anomaly_score = torch.zeros((N, grid_size[0] * grid_size[1]))

        cur_token_anomaly_score[:, mask] = (1. / normality_score).unsqueeze(1)
        # cur_token_anomaly_score[:, mask] = (1. - normality_score).unsqueeze(1)
        cur_token_weight = torch.zeros((N, grid_size[0] * grid_size[1]))
        # cur_token_weight[:, mask] = 1.

        if indx in scale_begin_indx[1:]:
            # deal with the first two scales
            token_anomaly_scores = token_anomaly_scores / token_weights
            scale_anomaly_scores.append(token_anomaly_scores)

            # another scale, calculate from scratch
            token_anomaly_scores = torch.zeros((N, self.grid_size[0] * self.grid_size[1]))
            token_weights = torch.zeros((N, self.grid_size[0] * self.grid_size[1]))

        token_weights += cur_token_weight
        token_anomaly_scores += cur_token_anomaly_score

    # deal with the last one
    token_anomaly_scores = token_anomaly_scores / token_weights
    scale_anomaly_scores.append(token_anomaly_scores)

    scale_anomaly_scores = torch.stack(scale_anomaly_scores, dim=0)
    scale_anomaly_scores = torch.mean(scale_anomaly_scores, dim=0)
    scale_anomaly_scores = 1. - 1. / scale_anomaly_scores

    anomaly_map = scale_anomaly_scores.reshape((N, grid_size[0], grid_size[1])).unsqueeze(1)
    return anomaly_map


# testCons()
# x = torch.Tensor([1])
# print(x)
# if x == 1:
#     print(x == 1)
#
# labels = torch.tensor([0, 0, 1])
# print(labels)
# testTrans()


# testWindClip()
# scale_anomaly_scores = torch.tensor([1,2,5],dtype=torch.float32).to(device)
# print(scale_anomaly_scores)
#
# scale_anomaly_scores = F.softmax(scale_anomaly_scores,dim=0)
# print(scale_anomaly_scores)
#
# scale_anomaly_scores = torch.mean(scale_anomaly_scores, dim=0)
# print(scale_anomaly_scores)
#
# scale_anomaly_scores = 1. / scale_anomaly_scores
# print(scale_anomaly_scores)
#
# scale_anomaly_scores = 1. - scale_anomaly_scores
# print(scale_anomaly_scores)

def generate():
    p_path = 'E:\\学院文件\\毕设\\数据集'
    good = "\\valid\\good\\img"
    un_good = "\\valid\\Ungood\\img"
    data_path_good = []
    data_path_un_good = []
    data_path = os.listdir(p_path)
    for i in data_path:
        if "tar.gz" in i:
            continue
        data_path_good.append(os.path.join(p_path, i + good))
        data_path_un_good.append(os.path.join(p_path, i + un_good))
    for g, ug in zip(data_path_good, data_path_un_good):
        print("#############################################################################")
        print(os.path.dirname(g))
        gm = os.listdir(g)
        print(getShot(gm, True))
        ugm = os.listdir(ug)
        print(getShot(ugm, False))


def getShot(img_list: list, good=True):
    if good:
        s = "n-0:"
    else:
        s = "a-0:"
    for i in img_list:
        s = s + " " + i
    return s


# generate()


def testCat():
    x = torch.tensor([1, 2, 3])
    y = torch.tensor([4, 5, 6])
    z = torch.cat((x, y), -1)
    z[z > 3] = z[z > 3] + 1
    print(z)


def testAnom():
    anomaly_map = torch.randn(size=[1, 2, 3, 3]).to(device)
    print(anomaly_map)
    anomaly_map = torch.softmax(anomaly_map, dim=1)
    print(anomaly_map)
    x = anomaly_map[:, 0, :, :]
    y = anomaly_map[:, 1, :, :]
    print(1 - x)
    print(y)
    z = 0.5 * (1 - x) + 0.5 * y
    print(z)


# testCat()
# testAnom()

def test_prompt(obj, device):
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
    prompt_templates = [prompt_templates_normal, prompt_templates_abnormal]
    text_features = []
    for i in range(len(prompt_state)):
        prompted_state = [state.format(obj) for state in prompt_state[i]]
        prompted_sentence = []
        for s in prompted_state:
            for template in prompt_templates[i]:
                prompted_sentence.append(template.format(s))
        prompted_sentence = tokenize(prompted_sentence).to(device)
        # class_embeddings = model.encode_text(prompted_sentence)
        # class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        # class_embedding = class_embeddings.mean(dim=0)
        # class_embedding /= class_embedding.norm()
        # text_features.append(class_embedding)
    text_features = torch.stack(text_features, dim=1).to(device)
    return text_features


# test_prompt("Liver", device)
#
# a = np.array([1,2,3])
# b = np.array([4,5,6])
# c = a + b
# print(c)

# testImgF()


def testTransform():
    width = 768
    heads = 8
    mlp_ratio = 4
    ls_init_value = 1e-5
    act_layer = nn.GELU
    norm_layer = nn.LayerNorm
    idx = 0
    model = ResidualAttentionBlock(
                width, heads, mlp_ratio, ls_init_value=ls_init_value, act_layer=act_layer, norm_layer=norm_layer,
                idx=idx)
    x = torch.randn(size=[768])
    y = model(x)
    print(y[0].shape)

# testTransform()
def testDataSet():
    kwargs = {'num_workers': 4, 'pin_memory': True} if use_cuda else {}
    train_dataset = MedTrainDataset("./data/", "Liver", 240, 4)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True, **kwargs)
