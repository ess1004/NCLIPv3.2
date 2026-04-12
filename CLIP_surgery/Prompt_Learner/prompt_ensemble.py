import os
from typing import Union, List
from pkg_resources import packaging
import torch
import numpy as np
from .ad_prompts import *
from CLIP_surgery.simple_tokenizer import SimpleTokenizer as _Tokenizer
# from open_clip import tokenizer
# simple_tokenizer = tokenizer.SimpleTokenizer()
from copy import deepcopy
import torch.nn as nn

_tokenizer = _Tokenizer()


def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result

def encode_text_with_prompt_ensemble(model, texts, device):
    prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw', '{} without defect', '{} without damage']
    prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
    prompt_state = [prompt_normal, prompt_abnormal]
    prompt_templates = ['a bad photo of a {}.', 'a low resolution photo of the {}.', 'a bad photo of the {}.', 'a cropped photo of the {}.', 'a bright photo of a {}.', 'a dark photo of the {}.', 'a photo of my {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.', 'a good photo of the {}.', 'a photo of one {}.', 'a close-up photo of the {}.', 'a photo of a {}.', 'a low resolution photo of a {}.', 'a photo of a large {}.', 'a blurry photo of a {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a photo of the small {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'a dark photo of a {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'there is a {} in the scene.', 'there is the {} in the scene.', 'this is a {} in the scene.', 'this is the {} in the scene.', 'this is one {} in the scene.']

    text_features = []
    for i in range(len(prompt_state)):
        prompted_state = [state.format(texts[0]) for state in prompt_state[i]]
        prompted_sentence = []
        for s in prompted_state:
            for template in prompt_templates:
                prompted_sentence.append(template.format(s))
        prompted_sentence = tokenize(prompted_sentence)
        class_embeddings = model.encode_text(prompted_sentence.to(device))
        class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        class_embedding = class_embeddings.mean(dim=0)
        class_embedding /= class_embedding.norm()
        text_features.append(class_embedding)

    text_features = torch.stack(text_features, dim=1).to(device).t()

    return text_features



def _get_clones(module, N):
    return nn.ModuleList([deepcopy(module) for i in range(N)])
class AnomalyCLIP_PromptLearner(nn.Module):
    def __init__(self, clip_model, design_details):
        super().__init__()
        classnames = ["object"]
        self.n_cls = len(classnames)
        # 提示词长度
        self.n_ctx = design_details["Prompt_length"]
        n_ctx_pos = self.n_ctx
        n_ctx_neg = self.n_ctx  # 正常类别和异常类别的提示词长度均设为ctx
        # 可学习文本嵌入的长度
        self.text_encoder_n_ctx = design_details["learnabel_text_embedding_length"]
        ctx_init_pos = ""
        ctx_init_neg = ""
        dtype = clip_model.transformer.get_cast_dtype()

        # 提示词嵌入向量的维度（对应CLIP最后一层每个token的长度）
        ctx_dim = clip_model.ln_final.weight.shape[0]

        
        self.classnames = classnames

        self.state_normal_list = [
            "{}",
        ]

        self.state_anomaly_list = [
            "damaged {}",
        ]
        
        normal_num = len(self.state_normal_list)
        anomaly_num = len(self.state_anomaly_list)
        self.normal_num = normal_num
        self.anomaly_num = anomaly_num

        # 若给定初始化词，则使用给定的词初始化词向量
        if ctx_init_pos and ctx_init_neg:
            # use given words to initialize context vectors
            ctx_init_pos = ctx_init_pos.replace("_", " ")
            ctx_init_neg = ctx_init_neg.replace("_", " ")
            n_ctx_pos = len(ctx_init_pos.split(" "))
            n_ctx_neg = len(ctx_init_neg.split(" "))
            # 初始化text成bpd编码
            prompt_pos = tokenize(ctx_init_pos)
            prompt_neg = tokenize(ctx_init_neg)
            with torch.no_grad():
                # 生成相应的text embedding
                embedding_pos = clip_model.token_embedding(prompt_pos).type(dtype)
                embedding_neg = clip_model.token_embedding(prompt_neg).type(dtype)
            # 这些是去除出来EOS 和 # CLS, EOS， 获得可学习的textual prompt
            # ctx_vectors_ 即为可学习的
            ctx_vectors_pos = embedding_pos[0, 1: 1 + n_ctx_pos, :]
            ctx_vectors_neg = embedding_neg[0, 1: 1 + n_ctx_neg, :]
            prompt_prefix_pos = ctx_init_pos
            prompt_prefix_neg = ctx_init_neg
            # 调整尺寸
            if True:
                ctx_vectors_pos_ = []
                ctx_vectors_neg_ = []
                for _ in range(self.n_cls):
                    ctx_vectors_pos_.append(deepcopy(ctx_vectors_pos))
                    ctx_vectors_neg_.append(deepcopy(ctx_vectors_neg))
                ctx_vectors_pos = torch.stack(ctx_vectors_pos_, dim=0)
                ctx_vectors_neg = torch.stack(ctx_vectors_neg_, dim=0)

        else:
            # Random Initialization
            # 初始化ctx_vectors_
            if True:
                print("Initializing class-specific contexts")
                #这里是cls是类的个数，n_ctx_pos代表learnable token的长度，ctx_dim表示prompt的dimension
                ctx_vectors_pos = torch.empty(self.n_cls, self.normal_num, n_ctx_pos, ctx_dim, dtype=dtype)
                ctx_vectors_neg = torch.empty(self.n_cls, self.anomaly_num, n_ctx_neg, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors_pos = torch.empty(n_ctx_pos, ctx_dim, dtype=dtype)
                ctx_vectors_neg = torch.empty(n_ctx_neg, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors_pos, std=0.02)
            nn.init.normal_(ctx_vectors_neg, std=0.02)
            # 初始化prompt_prefix_
            prompt_prefix_pos = " ".join(["X"] * n_ctx_pos)
            prompt_prefix_neg = " ".join(["X"] * n_ctx_neg)


        # learnabel_text_embedding_depth为文本潜空间优化的层数
        # 初始化可学习嵌入
        self.compound_prompts_depth = design_details["learnabel_text_embedding_depth"]

        # 里面包含了多个 nn.Parameter 对象，每个 nn.Parameter 都是一个形状为 (self.text_encoder_n_ctx, ctx_dim) 的张量。
        self.compound_prompts_text = nn.ParameterList([nn.Parameter(torch.empty(self.text_encoder_n_ctx, ctx_dim))
                                                      for _ in range(self.compound_prompts_depth - 1)])
        # 初始化每层的可学习token
        for single_para in self.compound_prompts_text:
            # print("single_para.shape:", single_para.shape)
            nn.init.normal_(single_para, std=0.02)

        # 创建线性层（好像未使用）
        single_layer = nn.Linear(ctx_dim, 896)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)


        self.ctx_pos = nn.Parameter(ctx_vectors_pos)  # to be optimized
        self.ctx_neg = nn.Parameter(ctx_vectors_neg)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]

        # template：从self.state_anomaly_list中取出的一个模板字符串，包含异常的类别
        # 根据前缀、正常/异常的种类，生成完整的prompt
        prompts_pos = [prompt_prefix_pos + " " + template.format(name) + "." for template in self.state_normal_list for name in classnames]
        prompts_neg = [prompt_prefix_neg + " " + template.format(name) + "." for template in self.state_anomaly_list for name in classnames]

        # tokenize文本提示词，并拼接为张量
        tokenized_prompts_pos = []
        tokenized_prompts_neg = []
     
        for p_pos in prompts_pos:
            tokenized_prompts_pos.append(tokenize(p_pos))
        for p_neg in prompts_neg:
            tokenized_prompts_neg.append(tokenize(p_neg))
        tokenized_prompts_pos = torch.cat(tokenized_prompts_pos)
        tokenized_prompts_neg = torch.cat(tokenized_prompts_neg)
        # 生成相应的text embedding，并调整形状
        with torch.no_grad():
            embedding_pos = clip_model.token_embedding(tokenized_prompts_pos).type(dtype)
            embedding_neg = clip_model.token_embedding(tokenized_prompts_neg).type(dtype)
            n, l, d = embedding_pos.shape
            print("embedding_pos", embedding_pos.shape)
            embedding_pos = embedding_pos.reshape(normal_num, self.n_cls, l, d).permute(1, 0, 2, 3)
            embedding_neg = embedding_neg.reshape(anomaly_num, self.n_cls, l, d).permute(1, 0, 2, 3)

        # 分割并缓存前缀与后缀
        self.register_buffer("token_prefix_pos", embedding_pos[:, :, :1, :] )
        self.register_buffer("token_suffix_pos", embedding_pos[:, :, 1 + n_ctx_pos:, :])
        self.register_buffer("token_prefix_neg", embedding_neg[:, :, :1, :])
        self.register_buffer("token_suffix_neg", embedding_neg[:, :, 1 + n_ctx_neg:, :])

        #  n 是提示词的数量，d 是每个提示词的维度（即 token 的数量）。
        n, d = tokenized_prompts_pos.shape
        # 调整为[self.n_cls:表示类别的数量（这里只有object），normal_num:设定的正常类状态词的个数，d:提示词token化后的长度]
        tokenized_prompts_pos = tokenized_prompts_pos.reshape(normal_num, self.n_cls, d).permute(1, 0, 2)
        n, d = tokenized_prompts_neg.shape
        tokenized_prompts_neg = tokenized_prompts_neg.reshape(anomaly_num, self.n_cls, d).permute(1, 0, 2)

        self.n_ctx_pos = n_ctx_pos
        self.n_ctx_neg = n_ctx_neg
        # tokenized_prompts = torch.cat([tokenized_prompts_pos, tokenized_prompts_neg], dim=0)  # torch.Tensor
        self.register_buffer("tokenized_prompts_pos", tokenized_prompts_pos)
        self.register_buffer("tokenized_prompts_neg", tokenized_prompts_neg)

        print("tokenized_prompts shape", self.tokenized_prompts_pos.shape, self.tokenized_prompts_neg.shape)

        print("tokenized_prompts shape", tokenized_prompts_pos.shape, tokenized_prompts_neg.shape)

    def forward(self, cls_id=None):
        

        ctx_pos = self.ctx_pos
        ctx_neg = self.ctx_neg
        # print("shape", self.ctx_pos[0:1].shape, ctx_pos.shape)
        prefix_pos = self.token_prefix_pos  # token_prefix_pos:(self.n_cls, normal_num, l, d)
        prefix_neg = self.token_prefix_neg
        suffix_pos = self.token_suffix_pos
        suffix_neg = self.token_suffix_neg

        # print(prefix_pos.shape, prefix_neg.shape)
        # 拼接提示词
        prompts_pos = torch.cat(
            [
                # N(the number of template), 1, dim
                prefix_pos,  # (n_cls, normal_num, 1, dim)  前缀
                ctx_pos,  # (n_cls, normal_num, n_ctx, dim)  可学习的文本
                suffix_pos,  # (n_cls, normal_num, *, dim)  后缀
            ],
            dim=2,
        )
        prompts_neg = torch.cat(
            [
                prefix_neg,  # (anomaly_num, n_cls, 1, dim)
                ctx_neg,  # (anomaly_num, n_cls, n_ctx, dim)
                suffix_neg,  # (anomaly_num, n_cls, *, dim)
            ],
            dim=2,
        )
        # 调整形状(self.n_cls, normal_num, l, d)至(n_cls * normal_num, l, d)
        _, _, l, d = prompts_pos.shape
        prompts_pos = prompts_pos.reshape(-1, l, d)
        _, _, l, d = prompts_neg.shape
        prompts_neg = prompts_neg.reshape(-1, l, d)
        # (n_cls*(normal_num+anomaly_num), l, d)
        prompts = torch.cat([prompts_pos, prompts_neg], dim=0)

        # tokenized的prompt
        _, l, d = self.tokenized_prompts_pos.shape
        # [self.n_cls，normal_num，d]->[self.n_cls*normal_num, d]
        tokenized_prompts_pos = self.tokenized_prompts_pos.reshape(-1,  d)
        _, l, d = self.tokenized_prompts_neg.shape
        tokenized_prompts_neg = self.tokenized_prompts_neg.reshape(-1,  d)
        tokenized_prompts = torch.cat((tokenized_prompts_pos, tokenized_prompts_neg), dim = 0)


        return prompts, tokenized_prompts,  self.compound_prompts_text

    def forward_PAD(self):
        raise NotImplementedError

class PromptLearner_PAD(nn.Module):
    def __init__(self, n_ctx,  # 表示每个正常提示的前缀的词的数量
                 n_pro,  # 每个batch正常Prompt的数量
                 n_ctx_ab,
                 n_pro_ab,
                 classname,
                 clip_model,  # CLIP模型实例
                 design_details,
                 pre=None,  # 精度选择
                 ):
        super(PromptLearner_PAD, self).__init__()

        if pre == 'fp16':
            dtype = torch.float16
        else:
            dtype = torch.float32
        dtype = clip_model.transformer.get_cast_dtype()

        classnames = classname
        if not classname:
            classnames = ["object"]
        self.n_cls = len(classnames)
        self.classnames = classnames

        # 提示词长度
        # self.n_ctx = design_details["Prompt_length"]
        n_ctx_pos = design_details["Prompt_length"]
        n_ctx_neg = design_details["Prompt_length"]  # 正常类别和异常类别的提示词长度均设为ctx
        # 可学习文本嵌入的长度
        self.text_encoder_n_ctx = design_details["learnabel_text_embedding_length"]
        # ctx_init_pos = ""
        # ctx_init_neg = ""

        # 提示词嵌入向量的维度（对应CLIP最后一层每个token的长度）
        ctx_dim = clip_model.ln_final.weight.shape[0]


        self.state_anomaly_list = state_anomaly
        self.n_ab_handle = len(state_anomaly)  # 手动定义的异常描述词数量，即MAP数量

        # normal_num = len(self.state_normal_list)
        anomaly_num = len(self.state_anomaly_list)
        # self.normal_num = normal_num
        self.anomaly_num = anomaly_num

        print("Initializing class-specific contexts")

        # 这里是cls是类的个数，n_ctx_pos代表learnable token的长度，ctx_dim表示prompt的dimension
        normal_ctx_vectors = torch.empty(self.n_cls, n_pro, n_ctx, ctx_dim, dtype=dtype)  # [*, 3, 4, dim]
        abnormal_ctx_vectors = torch.empty(self.n_cls, n_pro_ab, n_ctx_ab, ctx_dim, dtype=dtype)  # [*, 4, 1, dim]
        # "n_ctx": 4,
        # "n_pro": 3,
        # "n_ctx_ab": 1,
        # "n_pro_ab": 4}

        nn.init.normal_(normal_ctx_vectors, std=0.02)
        nn.init.normal_(abnormal_ctx_vectors, std=0.02)

        self.normal_ctx = nn.Parameter(normal_ctx_vectors)  # to be optimized
        self.abnormal_ctx = nn.Parameter(abnormal_ctx_vectors)  # to be optimized

        # 初始化prompt_prefix_
        normal_prompt_prefix = " ".join(["N"] * n_ctx)
        abnormal_prompt_prefix = " ".join(["A"] * n_ctx_ab)

        # learnabel_text_embedding_depth为文本潜空间优化的层数
        # 初始化可学习嵌入
        self.compound_prompts_depth = design_details["learnabel_text_embedding_depth"]

        # 里面包含了多个 nn.Parameter 对象，每个 nn.Parameter 都是一个形状为 (self.text_encoder_n_ctx, ctx_dim) 的张量。
        self.compound_prompts_text = nn.ParameterList([nn.Parameter(torch.empty(self.text_encoder_n_ctx, ctx_dim))
                                                       for _ in range(self.compound_prompts_depth - 1)])
        # 初始化每层的可学习token
        for single_para in self.compound_prompts_text:
            # print("single_para", single_para.shape)
            nn.init.normal_(single_para, std=0.02)

        #####################################################
        # 原生版本
        for name in classnames:
            # normal prompt
            normal_prompts = [normal_prompt_prefix + " " + name + "." for _ in range(n_pro)]
            # abnormal prompt
            abnormal_prompts_handle = [normal_prompt_prefix + " " + state.format(name) + "." for state in state_anomaly for _ in range(n_pro)]
            abnormal_prompts_learned = [normal_prompt_prefix + " " + abnormal_prompt_prefix + " " + name + "." for _ in range(n_pro_ab) for _ in range(n_pro)]
            # abnormal_prompts_learned = [normal_prompt_prefix + " " + name + " " + abnormal_prompt_prefix + "." for _ in
            #                             range(n_pro_ab) for _ in range(n_pro)]

        # # tokenize文本提示词，并拼接为张量
        # tokenized_prompts_pos = []
        # tokenized_prompts_neg = []
        # for p_pos in prompts_pos:
        #     tokenized_prompts_pos.append(tokenize(p_pos))
        # for p_neg in prompts_neg:
        #     tokenized_prompts_neg.append(tokenize(p_neg))
        # tokenized_prompts_pos = torch.cat(tokenized_prompts_pos)
        # tokenized_prompts_neg = torch.cat(tokenized_prompts_neg)
        # tokenize文本提示词，并拼接为张量
        # tokenized_normal_prompts = tokenize(normal_prompts)
        tokenized_normal_prompts = torch.cat([tokenize(p) for p in normal_prompts])
        tokenized_abnormal_prompts_handle = torch.cat([tokenize(p) for p in abnormal_prompts_handle])
        tokenized_abnormal_prompts_learned = torch.cat([tokenize(p) for p in abnormal_prompts_learned])


        # 生成相应的text embedding，并调整形状
        # with torch.no_grad():
        #     embedding_pos = clip_model.token_embedding(tokenized_prompts_pos).type(dtype)
        #     embedding_neg = clip_model.token_embedding(tokenized_prompts_neg).type(dtype)
        #     n, l, d = embedding_pos.shape
        #     print("embedding_pos", embedding_pos.shape)
        #     embedding_pos = embedding_pos.reshape(normal_num, self.n_cls, l, d).permute(1, 0, 2, 3)
        #     embedding_neg = embedding_neg.reshape(anomaly_num, self.n_cls, l, d).permute(1, 0, 2, 3)
        with torch.no_grad():

            normal_embedding = clip_model.token_embedding(tokenized_normal_prompts).type(dtype)
            abnormal_embedding_handle = clip_model.token_embedding(tokenized_abnormal_prompts_handle).type(dtype)
            abnormal_embedding_learned = clip_model.token_embedding(tokenized_abnormal_prompts_learned).type(dtype)
            n, l, d = normal_embedding.shape
            normal_embedding = normal_embedding.reshape(-1, self.n_cls, l, d).permute(1, 0, 2, 3)
            abnormal_embedding_handle = abnormal_embedding_handle.reshape(-1, self.n_cls, l, d).permute(1, 0, 2, 3)
            abnormal_embedding_learned = abnormal_embedding_learned.reshape(-1, self.n_cls, l, d).permute(1, 0, 2, 3)


        # 分割并缓存前缀与后缀
        # self.register_buffer("token_prefix_pos", embedding_pos[:, :, :1, :])
        # self.register_buffer("token_suffix_pos", embedding_pos[:, :, 1 + n_ctx_pos:, :])
        # self.register_buffer("token_prefix_neg", embedding_neg[:, :, :1, :])
        # self.register_buffer("token_suffix_neg", embedding_neg[:, :, 1 + n_ctx_neg:, :])
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("normal_token_prefix", normal_embedding[:, :, :1, :])  # SOS
        self.register_buffer("normal_token_suffix", normal_embedding[:, :, 1 + n_ctx:, :])  # CLS, EOS # 保留classname
        self.register_buffer("abnormal_token_prefix_handle", abnormal_embedding_handle[:, :, :1, :])  # SOS
        # 去除填充的["N"] * n_ctx， 保留手动设定的异常文本Manual anomaly suffix
        self.register_buffer("abnormal_token_suffix_handle", abnormal_embedding_handle[:, :, 1 + n_ctx:, :])  # CLS, EOS
        self.register_buffer("abnormal_token_prefix_learned", abnormal_embedding_learned[:, :, :1, :])  # SOS
        # 保留classname
        self.register_buffer("abnormal_token_suffix_learned", abnormal_embedding_learned[:, :, 1 + n_ctx + n_ctx_ab:, :])  # CLS, EOS


        #  n 是提示词的数量，d 是每个提示词的维度（即 token 的数量）。也可记为句子长度l
        n, d = tokenized_normal_prompts.shape
        # 调整为[self.n_cls:表示类别的数量（这里只有object），n_pro:设定的正常提示词个数，d:提示词token化后的长度]
        tokenized_normal_prompts = tokenized_normal_prompts.reshape(n_pro, self.n_cls, d).permute(1, 0, 2)
        self.register_buffer("tokenized_normal_prompts", tokenized_normal_prompts) # torch.Tensor

        n, d = tokenized_abnormal_prompts_handle.shape
        tokenized_abnormal_prompts_handle = tokenized_abnormal_prompts_handle.reshape(n_pro*anomaly_num, self.n_cls, d).permute(1, 0, 2)
        self.register_buffer("tokenized_abnormal_prompts_handle", tokenized_abnormal_prompts_handle) # torch.Tensor

        n, d = tokenized_abnormal_prompts_learned.shape
        tokenized_abnormal_prompts_learned = tokenized_abnormal_prompts_learned.reshape(n_pro*n_pro_ab, self.n_cls, d).permute(1, 0, 2)
        self.register_buffer("tokenized_abnormal_prompts_learned", tokenized_abnormal_prompts_learned) # torch.Tensor

        self.num_tokenized_normal_prompts = None
        self.num_tokenized_abnormal_prompts = None
        # self.n_ctx_pos = n_ctx_pos
        # self.n_ctx_neg = n_ctx_neg
        # # tokenized_prompts = torch.cat([tokenized_prompts_pos, tokenized_prompts_neg], dim=0)  # torch.Tensor
        # self.register_buffer("tokenized_prompts_pos", tokenized_prompts_pos)
        # self.register_buffer("tokenized_prompts_neg", tokenized_prompts_neg)

        self.n_pro = n_pro
        self.n_ctx = n_ctx
        self.n_pro_ab = n_pro_ab
        self.n_ctx_ab = n_ctx_ab

        print("self.tokenized_prompts shape",
              self.tokenized_normal_prompts.shape,
              self.tokenized_abnormal_prompts_handle.shape,
              self.tokenized_abnormal_prompts_learned.shape)
        # print("tokenized_prompts shape", tokenized_prompts_pos.shape, tokenized_prompts_neg.shape)

    def forward(self):
        # ctx_pos = self.ctx_pos
        # ctx_neg = self.ctx_neg
        # # print("shape", self.ctx_pos[0:1].shape, ctx_pos.shape)
        # prefix_pos = self.token_prefix_pos  # token_prefix_pos:(self.n_cls, normal_num, l, d)
        # prefix_neg = self.token_prefix_neg
        # suffix_pos = self.token_suffix_pos
        # suffix_neg = self.token_suffix_neg

        # print(prefix_pos.shape, prefix_neg.shape)
        normal_prefix = self.normal_token_prefix
        normal_ctx = self.normal_ctx
        normal_suffix = self.normal_token_suffix
        # 拼接提示词
        # NPs
        NPs = torch.cat(
            [normal_prefix,  # (n_cls, n_pro, 1, dim)
             normal_ctx,            # (n_cls, n_pro, n_ctx, dim)
             normal_suffix          # (n_cls, n_pro, *, dim)
             ],
            dim=2
        )
        _, _, l, d = NPs.shape
        NPs = NPs.reshape(-1, l, d)
        # _, _, l, d = prompts_pos.shape
        # prompts_pos = prompts_pos.reshape(-1, l, d)

        # MAPs
        n_ab_handle = self.n_ab_handle  # handle abnormal prompt, 手动定义的异常描述词数量，即MAP数量
        # n_ctx,  # 表示每个正常提示的前缀的词的数量
        # n_pro,  # 每个batch正常Prompt的数量
        n_cls, n_pro, n_ctx, dim = normal_ctx.shape  # self.n_cls, n_pro, n_ctx, ctx_dim
        abnormal_prefix_handle = self.abnormal_token_prefix_handle
        abnormal_suffix_handle = self.abnormal_token_suffix_handle
        normal_ctx1 = normal_ctx.unsqueeze(1).expand(-1, n_ab_handle, -1, -1, -1).reshape(n_cls, -1, n_ctx, dim)
        MAPs = torch.cat(
            [
                abnormal_prefix_handle,     # (n_cls, n_pro * n_ab_handle, 1, dim)
                normal_ctx1,                # (n_cls, n_pro * n_ab_handle, n_ctx, dim)
                abnormal_suffix_handle,     # (n_cls, n_pro * n_ab_handle, *, dim)
            ],
            dim=2,
        )
        _, _, l, d = MAPs.shape
        MAPs = MAPs.reshape(-1, l, d)

        # LAPs
        abnormal_prefix_learned = self.abnormal_token_prefix_learned  # (self.n_cls, -1, l, d)
        abnormal_suffix_learned = self.abnormal_token_suffix_learned
        abnormal_ctx = self.abnormal_ctx  # self.n_cls, n_pro_ab, n_ctx_ab, ctx_dim

        n_cls, n_pro_ad, n_ctx_ad, dim_ad = abnormal_ctx.shape
        normal_ctx2 = normal_ctx.unsqueeze(1).expand(-1, self.n_pro_ab, -1, -1, -1).reshape(n_cls, -1, n_ctx, dim)
        abnormal_ctx = abnormal_ctx.unsqueeze(1).expand(-1, self.n_pro, -1, -1, -1).reshape(n_cls, -1, n_ctx_ad, dim_ad)
        LAPs = torch.cat(
            [
                abnormal_prefix_learned,        # (n_cls, n_pro * n_pro_ab, 1, dim)
                normal_ctx2,                    # (n_cls, n_pro * n_pro_ab, n_ctx, dim)
                abnormal_ctx,                   # (n_cls, n_pro * n_pro_ab, n_ctx_ab, dim)
                abnormal_suffix_learned,        # (n_cls, n_pro * n_pro_ab, *, dim)
            ],
            dim=2,
        )
        _, _, l, d = LAPs.shape
        LAPs = LAPs.reshape(-1, l, d)
        # prompts_pos = torch.cat(
        #     [
        #         # N(the number of template), 1, dim
        #         prefix_pos,  # (n_cls, normal_num, 1, dim)  前缀
        #         ctx_pos,  # (n_cls, normal_num, n_ctx, dim)  可学习的文本
        #         suffix_pos,  # (n_cls, normal_num, *, dim)  后缀
        #     ],
        #     dim=2,
        # )
        # prompts_neg = torch.cat(
        #     [
        #         prefix_neg,  # (anomaly_num, n_cls, 1, dim)
        #         ctx_neg,  # (anomaly_num, n_cls, n_ctx, dim)
        #         suffix_neg,  # (anomaly_num, n_cls, *, dim)
        #     ],
        #     dim=2,
        # )
        # 调整形状(self.n_cls, normal_num, l, d)至(n_cls * normal_num, l, d)

        # [self.n_cls, normal_num, l]
        _, _, l = self.tokenized_normal_prompts.shape
        tokenized_normal_prompts = self.tokenized_normal_prompts.reshape(-1, l)
        _, n, l = self.tokenized_normal_prompts.shape
        self.num_tokenized_normal_prompts = n

        _, _, l = self.tokenized_abnormal_prompts_handle.shape
        tokenized_abnormal_prompts_handle = self.tokenized_abnormal_prompts_handle.reshape(-1, l)
        _, _, l = self.tokenized_abnormal_prompts_learned.shape
        tokenized_abnormal_prompts_learned = self.tokenized_abnormal_prompts_learned.reshape(-1, l)
        self.tokenized_abnormal_prompts = torch.cat(
            [tokenized_abnormal_prompts_handle,
                    tokenized_abnormal_prompts_learned], dim=0)
        n, l = self.tokenized_abnormal_prompts.shape
        self.tokenized_abnormal_prompts = n

        # _, _, l, d = prompts_pos.shape
        # prompts_pos = prompts_pos.reshape(-1, l, d)
        # _, _, l, d = prompts_neg.shape
        # prompts_neg = prompts_neg.reshape(-1, l, d)
        # # (n_cls*(normal_num+anomaly_num), l, d)
        # prompts = torch.cat([prompts_pos, prompts_neg], dim=0)
        #
        # # tokenized的prompt
        # _, l, d = self.tokenized_prompts_pos.shape
        # # [self.n_cls，normal_num，d]->[self.n_cls*normal_num, d]
        # tokenized_prompts_pos = self.tokenized_prompts_pos.reshape(-1,  d)
        # _, l, d = self.tokenized_prompts_neg.shape
        # tokenized_prompts_neg = self.tokenized_prompts_neg.reshape(-1,  d)
        # tokenized_prompts = torch.cat((tokenized_prompts_pos, tokenized_prompts_neg), dim = 0)


        # return prompts, tokenized_prompts,  self.compound_prompts_text
        return (NPs, MAPs, LAPs,  # [3(正常prompt句子个数), 77(token数量，即句子长度), 768(dim)], [24, 77, 768], [12, 77, 768]
                tokenized_normal_prompts,  # [3, 77]  其中前8个不为0
                tokenized_abnormal_prompts_handle,
                tokenized_abnormal_prompts_learned,
                self.compound_prompts_text)