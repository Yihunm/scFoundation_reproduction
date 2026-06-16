# Copyright 2023 BioMap (Beijing) Intelligence Technology Limited
"""scFoundation 官方模型加载工具，已补充 CPU/CUDA 兼容。

原文件会根据 checkpoint 重建模型结构并加载预训练权重。本复现保留该逻辑，
但把模型放到用户指定的设备上，而不是固定使用 CUDA。
"""

import torch
import sys 
import os
import numpy as np
import random
from pretrainmodels import select_model
import math

def next_16x(x):
    return int(math.ceil(x / 16) * 16)

def seed_all(seed, cuda_deterministic=False):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if cuda_deterministic: # 更慢，但复现性更好
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

def gatherDatanopad(data, labels, pad_token_id):
    """收集非零 token，不额外添加伪 padding 列。"""

    max_num = labels.sum(1)
    none_labels = ~labels
    labels = labels.float()
    labels[none_labels] = torch.tensor(-float('Inf'), device=labels.device)

    tmp_data = torch.tensor([(i + 1) * 20000 for i in range(labels.shape[1], 0, -1)], device=labels.device)
    labels += tmp_data


    fake_label_gene_idx = labels.topk(max_num).indices

    new_data = torch.gather(data, 1, fake_label_gene_idx)

    padding_labels = (new_data == pad_token_id)

    return new_data, padding_labels

def gatherData(data, labels, pad_token_id):
    """选择有表达的基因，并把每个细胞补齐到同一序列长度。"""

    value_nums = labels.sum(1)
    max_num = max(value_nums)


    # 添加伪 padding 列，使 top-k 选择后每一行长度一致。
    fake_data = torch.full((data.shape[0], max_num), pad_token_id,
                           device=data.device)
    data = torch.hstack([data, fake_data])

    fake_label = torch.full((labels.shape[0], max_num), 1,
                            device=labels.device)
    none_labels = ~labels
    labels = labels.float()
    labels[none_labels] = torch.tensor(-float('Inf'), device=labels.device)

    tmp_data = torch.tensor([(i + 1) * 20000 for i in range(labels.shape[1], 0, -1)], device=labels.device)
    labels += tmp_data

    labels = torch.hstack([labels, fake_label])

    # topk 在优先选择目标标签的同时保留原始基因顺序。
    fake_label_gene_idx = labels.topk(max_num).indices

    new_data = torch.gather(data, 1, fake_label_gene_idx)

    padding_labels = (new_data == pad_token_id)

    return new_data, padding_labels


def convertconfig(ckpt, device):
    """把 MMF 风格的 checkpoint 块转换为本地模型配置。"""

    newconfig = {}
    newconfig['config']={}
    model_type = ckpt['config']['model']
    
    for key, val in ckpt['config']['model_config'][model_type].items():
        newconfig['config'][key]=val
        
    for key, val in ckpt['config']['dataset_config']['rnaseq'].items():
        newconfig['config'][key]=val
        
    if model_type == 'performergau_resolution':
        model_type = 'performer_gau'
    
    import collections
    d = collections.OrderedDict()
    for key, val in ckpt['state_dict'].items():
        # 去掉保存权重时使用的 "model." 前缀。
        d[str(key).split('model.')[1]]=val
        
    newconfig['config']['model_type']=model_type
    newconfig['model_state_dict']=d
    newconfig['config']['pos_embed']=False
    newconfig['config']['device']=str(device)
    return newconfig

def load_model(best_ckpt_path, device):
    """加载非 MMF checkpoint，并把模型放到指定设备。"""

    model_data = torch.load(best_ckpt_path,map_location=device)
    if not model_data.__contains__('config'):
        print('***** No config *****')
        config={}
        config['model_type']='flash_all'
    else:
        config=model_data['config']
        print(config)
    if not config.__contains__('qv_dim'):
        if config['model'] != 'mae_autobin':
            if config.__contains__('dim_head'):
                config['qv_dim']=config['dim_head']
            else:
                print('***** No qv_dim ***** set 64')
                config['qv_dim']= 64
    if not config.__contains__('ppi_edge'):
        config['ppi_edge']=None
    model = select_model(config)
    model_state_dict = model_data['model_state_dict']    
    model.load_state_dict(model_state_dict)
    # 复现补丁：使用 .to(device)，避免固定调用 CUDA。
    return model.to(device),config

def load_model_frommmf(best_ckpt_path, key='gene', device=None):
    """加载官方 MMF checkpoint 中的 gene、cell 或 rde 分支。"""

    if device is None:
        # 有 CUDA 时保留原始行为，否则自动回落到 CPU。
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)
    # 官方 checkpoint 除了张量外还保存了嵌套配置字典，因此不能只加载权重。
    model_data = torch.load(
        best_ckpt_path, map_location=device, weights_only=False
    )
    model_data = model_data[key]
    model_data = convertconfig(model_data, device)
    if not model_data.__contains__('config'):
        print('***** No config *****')
        config={}
        config['model_type']='flash_all'
    else:
        config=model_data['config']
        print(config)
    if not config.__contains__('qv_dim'):
        if config['model'] != 'mae_autobin':
            if config.__contains__('dim_head'):
                config['qv_dim']=config['dim_head']
            else:
                print('***** No qv_dim ***** set 64')
                config['qv_dim']= 64
    if not config.__contains__('ppi_edge'):
        config['ppi_edge']=None
    model = select_model(config)
    model_state_dict = model_data['model_state_dict']    
    model.load_state_dict(model_state_dict)
    # 复现补丁：支持课程作业常见的纯 CPU 机器。
    return model.to(device),config

def main_gene_selection(X_df, gene_list):
    """
    功能：
        按目标基因列表重建输入表达矩阵。
    参数：
        X_df：行是细胞、列是基因的表达矩阵。
        gene_list：官方要求的目标基因列表。
    返回：
        X_df：按官方基因顺序重排后的表达矩阵。
        to_fill_columns：原数据缺失、因此用 0 填充的基因列表。
    """
    to_fill_columns = list(set(gene_list) - set(X_df.columns))
    padding_df = pd.DataFrame(np.zeros((X_df.shape[0], len(to_fill_columns))), 
                              columns=to_fill_columns, 
                              index=X_df.index)
    X_df = pd.DataFrame(np.concatenate([df.values for df in [X_df, padding_df]], axis=1), 
                        index=X_df.index, 
                        columns=list(X_df.columns) + list(padding_df.columns))
    X_df = X_df[gene_list]
    
    var = pd.DataFrame(index=X_df.columns)
    var['mask'] = [1 if i in to_fill_columns else 0 for i in list(var.index)]
    return X_df, to_fill_columns

def get_genename():
    gene_list_df = pd.read_csv('./OS_scRNA_gene_index.19264.tsv', header=0, delimiter='\t')
    return list(gene_list_df['gene_name'])

def save_AUCs(AUCs, filename):
    with open(filename, 'a') as f:
        f.write('\t'.join(map(str, AUCs)) + '\n')

def getEncoerDecoderData(data, data_raw, config):
    """为 gene-level 输出构造 encoder/decoder 输入张量。"""

    decoder_data = data.clone().detach()
    decoder_data_padding = torch.full_like(data, False, dtype=torch.bool).to(data.device)

    encoder_data_labels = data_raw > 0
    # encoder 只接收有表达的基因；decoder 保留完整基因轴。
    encoder_data, encoder_data_padding = gatherData(decoder_data, encoder_data_labels,
                                                    config['pad_token_id'])
    new_data_raw = data_raw
    data_gene_ids = torch.arange(data.shape[1], device=data.device).repeat(data.shape[0], 1)
    encoder_position_gene_ids, _ = gatherData(data_gene_ids, encoder_data_labels,
                                                config['pad_token_id'])
    decoder_position_gene_ids = data_gene_ids
    data_mask_labels = None

    encoder_position_gene_ids[encoder_data_padding] = config["seq_len"]
    decoder_position_gene_ids[decoder_data_padding] = config["seq_len"]

    return encoder_data, encoder_position_gene_ids, encoder_data_padding, encoder_data_labels, decoder_data, decoder_data_padding, new_data_raw, data_mask_labels, decoder_position_gene_ids
