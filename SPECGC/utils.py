"""
Utility functions for SimGC:
- Dataset loading via PyG -> Pyg2Dpr conversion
- Optional standardization/undirected processing for specific datasets
- Transd2Ind inductive split wrapper
- gcn_norm for edge normalization (tensor or SparseTensor)
- Misc helpers: accuracy-based evaluation, KD loss, etc.
"""

import os.path as osp
import os
import numpy as np
import scipy.sparse as sp
import torch
import torch_geometric.transforms as T
import torch.nn.functional as F
import torch.nn as nn
import deeprobust.graph.utils as utils
import faiss

from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.datasets import Planetoid
from torch_geometric.datasets.amazon_products import AmazonProducts
from torch_geometric.datasets.reddit import Reddit
from torch_geometric.datasets.reddit2 import Reddit2
from torch_geometric.datasets.flickr import Flickr
from torch_geometric.datasets.s3dis import S3DIS
from torch_geometric.datasets.webkb import WebKB # cornell , texas, wisconsin
from torch_geometric.datasets.wikipedia_network import WikipediaNetwork # chameleon, squirrel
from torch_geometric.datasets.actor import Actor # actor
# HeterophilousGraphDataset is loaded directly from .npz files
# No need to import the class

from deeprobust.graph.data import Dataset
from deeprobust.graph.utils import get_train_val_test
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from deeprobust.graph.utils import *
from torch_geometric.loader import NeighborSampler
from torch_geometric.utils import add_remaining_self_loops, to_undirected, dropout_adj
from torch_geometric.loader import *
from torch_sparse import SparseTensor

# Heterophily dataset support
#from utils_heterophily import get_heterophily_dataset


def normalize_adj_tensor(adj, sparse=False):
    """D^{-1/2} A D^{-1/2} normalization for adjacency tensor.

    Args:
        adj: torch sparse tensor (sparse=True) or dense tensor (sparse=False)
        sparse: treat adj as torch sparse COO tensor
    Returns:
        normalized adjacency, same type as input
    """
    if sparse:
        device = adj.device
        r, c = adj._indices()
        v = adj._values().float()
        n = adj.shape[0]
        degree = torch.zeros(n, device=device)
        degree.scatter_add_(0, r, v)
        d_inv_sqrt = degree.pow(-0.5)
        d_inv_sqrt[d_inv_sqrt == float('inf')] = 0.
        v_norm = d_inv_sqrt[r] * v * d_inv_sqrt[c]
        return torch.sparse_coo_tensor(torch.stack([r, c]), v_norm, adj.shape, device=device)
    else:
        degree = adj.sum(1)
        d_inv_sqrt = degree.pow(-0.5)
        d_inv_sqrt[d_inv_sqrt == float('inf')] = 0.
        d_mat = torch.diag(d_inv_sqrt)
        return d_mat @ adj @ d_mat

def get_dataset(name, normalize_features=False, transform=None,
                override_fixed_split: bool = False,
                val_size: float = 0.2,
                test_size: float = 0.2,
                split_seed: int = None,
                kfold: int = 0,
                kfold_index: int = 0):
    """Load dataset and return a Pyg2Dpr wrapper.

    Args:
        name: dataset name (e.g., 'ogbn-arxiv', 'cora', 'reddit2', ...)
        normalize_features: whether to apply T.NormalizeFeatures()
        transform: additional PyG transform
    Returns:
        Pyg2Dpr: contains scipy adj, numpy features/labels, and split indices
    """
    # Normalize dataset name to be robust against cases like '@Texas/' or wrong casing
    _name_str = str(name).strip()
    _name_str = _name_str.strip('@').strip('/')
    name_lower = _name_str.lower()

    if name_lower in ['ogbn-arxiv', 'ogbn-products', 'ogbn-papers100m']:
        root = osp.join(osp.dirname(osp.realpath(__file__)), 'dataset')
    else:
        root = osp.join(osp.dirname(osp.realpath(__file__)), 'data')

    if name_lower in ['ogbn-arxiv', 'ogbn-products', 'ogbn-papers100m']:
        ogb_name = 'ogbn-papers100M' if name_lower == 'ogbn-papers100m' else name_lower
        dataset = PygNodePropPredDataset(name=ogb_name, root=root, transform=T.ToSparseTensor())
    elif name_lower in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root, name_lower)
    elif name_lower=='amazon-products':
        dataset = AmazonProducts(root+'/'+name)
    elif name_lower=='reddit':
        dataset = Reddit(root+'/'+name)
    elif name_lower=='reddit2':
        dataset = Reddit2(root+'/'+name)
    elif name_lower=='flickr':
        dataset = Flickr(root+'/'+name)
    elif name_lower=='s3dis':
        dataset = S3DIS(root+'/'+name)
        if os.path.exists(root+'/temp/edge_index_'+name+'.pt'):
            dataset.data.edge_index = torch.load(f'{root}/temp/edge_index_{name}.pt')
        else:
            k = 10
            feat_np = dataset.data.pos.numpy()
            index = faiss.IndexFlatL2(feat_np.shape[1])
            index.add(feat_np)
            D, I = index.search(feat_np, k+1)
            source_nodes = torch.arange(len(dataset.data.y)).unsqueeze(1).repeat(1, k)
            I_torch = torch.from_numpy(I[:, 1:]).long().clone()
            dataset.data.edge_index = torch.cat((source_nodes.view(-1), I_torch.view(-1))).view(2, -1)
            torch.save(dataset.data.edge_index, f'{root}/temp/edge_index_{name}.pt')
    elif name_lower in ['chameleon', 'squirrel']:
        dataset = WikipediaNetwork(root+'/'+name_lower, name_lower)
    elif name_lower == 'actor':
        dataset = Actor(root+'/actor')
    elif name_lower in ['roman-empire', 'amazon-ratings', 'minesweeper', 'tolokers', 'questions']:
        # Load from .npz file directly (user has already downloaded the files)
        npz_file_map = {
            'roman-empire': 'roman_empire.npz',
            'amazon-ratings': 'amazon_ratings.npz',
            'minesweeper': 'minesweeper.npz',
            'tolokers': 'tolokers.npz',
            'questions': 'questions.npz'
        }
        
        npz_filename = npz_file_map.get(name_lower)
        if npz_filename is None:
            raise NotImplementedError(f"Unknown heterophilous dataset: {name_lower}")
        
        npz_path = osp.join(root, npz_filename)
        
        if not osp.exists(npz_path):
            raise FileNotFoundError(f"Dataset file not found: {npz_path}\n"
                                  f"Please download {npz_filename} and place it in {root}/")
        
        # Load .npz file
        data_npz = np.load(npz_path, allow_pickle=True)
        
        # Extract data
        node_features = torch.from_numpy(data_npz['node_features']).float()
        node_labels = torch.from_numpy(data_npz['node_labels']).long()
        edges = torch.from_numpy(data_npz['edges']).long().t()  # (2, E)
        
        # Make undirected
        edges = to_undirected(edges, num_nodes=node_features.size(0))
        
        # Create PyG Data object
        from torch_geometric.data import Data
        data_obj = Data(
            x=node_features,
            edge_index=edges,
            y=node_labels
        )
        
        # Add train/val/test masks (use first split if multiple splits exist)
        if 'train_masks' in data_npz:
            train_masks = data_npz['train_masks']
            val_masks = data_npz['val_masks']
            test_masks = data_npz['test_masks']
            
            # Use the first split (index 0) or kfold_index if specified
            split_idx = int(kfold_index) if kfold > 1 and kfold_index < train_masks.shape[0] else 0
            data_obj.train_mask = torch.from_numpy(train_masks[split_idx]).bool()
            data_obj.val_mask = torch.from_numpy(val_masks[split_idx]).bool()
            data_obj.test_mask = torch.from_numpy(test_masks[split_idx]).bool()
        
        # Create a simple dataset wrapper
        class SimpleDataset:
            def __init__(self, data):
                self.data = data
                self.name = name_lower
        
        dataset = SimpleDataset(data_obj)
    elif name_lower in ['cornell', 'texas', 'wisconsin']:
        webkb_map = {'cornell': 'Cornell', 'texas': 'Texas', 'wisconsin': 'Wisconsin'}
        proper_name = webkb_map[name_lower]
        dataset = WebKB(root+'/'+proper_name, proper_name)
    #elif name in ['cornell', 'film', 'texas', 'wisconsin']:
        # Heterophily dataset support
    #    heterophily_root = osp.join(osp.dirname(osp.realpath(__file__)), 'heterophily_dataset')
    #    return get_heterophily_dataset(name, normalize_features=normalize_features, root_dir=heterophily_root)
    else:
        raise NotImplementedError

    if transform is not None and normalize_features:#ogb不管用
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:#归一
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform

    dpr_data = Pyg2Dpr(
        dataset,
        override_fixed_split=override_fixed_split,
        split_seed=split_seed,
        val_size=val_size,
        test_size=test_size,
        kfold=kfold,
        kfold_index=kfold_index,
    )
    if name_lower in ['ogbn-arxiv', 'reddit2']:
        feat, idx_train = dpr_data.features, dpr_data.idx_train
        feat_train = feat[idx_train]
        scaler = StandardScaler()
        scaler.fit(feat_train)
        feat = scaler.transform(feat)
        dpr_data.features = feat

    return dpr_data


class Pyg2Dpr(Dataset):# input dataset and get the divided one. if we input partitioned dataset, then we can get what we want
    def __init__(self, pyg_data,
                 override_fixed_split: bool = False,
                 split_seed: int = None,
                 val_size: float = 0.2,
                 test_size: float = 0.2,
                 kfold: int = 0,
                 kfold_index: int = 0,
                 **kwargs):
        try:
            splits = pyg_data.get_idx_split()
        except:
            pass

        try:
            dataset_name = pyg_data.name
        except:
            pass

        pyg_data = pyg_data.data

        try:
            if dataset_name == 'ogbn-papers100M':
                pyg_data.edge_index, _ = dropout_adj(pyg_data.edge_index, p = 0.4, num_nodes= pyg_data.num_nodes)
            if dataset_name in ['ogbn-arxiv', 'ogbn-papers100M']: 
                pyg_data.edge_index = to_undirected(edge_index=pyg_data.edge_index, edge_attr=None, num_nodes=pyg_data.num_nodes)
        except:
            pass
        
        n = pyg_data.num_nodes
        self.adj = sp.csr_matrix((np.ones(pyg_data.edge_index.shape[1]),# 化为普通的稀疏矩阵
            (pyg_data.edge_index[0], pyg_data.edge_index[1])), shape=(n, n))
        self.features = pyg_data.x.numpy()
        self.labels = pyg_data.y.numpy()
        if self.labels.shape[-1]==107:
            self.labels = np.argmax(self.labels, -1)
        if len(self.labels.shape) == 2 and self.labels.shape[1] == 1:
            self.labels = self.labels.reshape(-1) # ogb-arxiv needs to reshape
            
        use_fixed = hasattr(pyg_data, 'train_mask') and (not override_fixed_split) and (kfold is None or kfold <= 1)

        if use_fixed:
            # PyG 제공 고정 분할 사용
            self.idx_train = mask_to_index(pyg_data.train_mask, n)
            self.idx_val = mask_to_index(pyg_data.val_mask, n)
            self.idx_test = mask_to_index(pyg_data.test_mask, n)
            self.name = 'Pyg2Dpr'
        else:
            # 무작위 분할 또는 K-fold 분할
            rng_seed = split_seed
            idx_all = np.arange(n)
            y_all = self.labels
            if (kfold is not None) and (kfold > 1):
                # StratifiedKFold로 테스트 폴드를 선택, 나머지에서 검증 분할
                skf = StratifiedKFold(n_splits=kfold, shuffle=True, random_state=rng_seed)
                chosen_trainval, chosen_test = None, None
                for idx_fold, (trainval_idx, test_idx) in enumerate(skf.split(idx_all, y_all)):
                    if idx_fold == int(kfold_index):
                        chosen_trainval, chosen_test = trainval_idx, test_idx
                        break
                if chosen_trainval is None:
                    # 인덱스 범위 초과 시 첫 폴드 사용
                    chosen_trainval, chosen_test = next(iter(StratifiedKFold(n_splits=kfold, shuffle=True, random_state=rng_seed).split(idx_all, y_all)))
                # train/val 분할 (trainval에서 stratified)
                try:
                    idx_train, idx_val = train_test_split(
                        chosen_trainval, test_size=val_size,
                        random_state=rng_seed,
                        stratify=y_all[chosen_trainval])
                except Exception:
                    idx_train, idx_val = train_test_split(
                        chosen_trainval, test_size=val_size,
                        random_state=rng_seed,
                        stratify=None)
                idx_test = chosen_test
                self.idx_train, self.idx_val, self.idx_test = np.array(idx_train), np.array(idx_val), np.array(idx_test)
                self.name = f'Pyg2Dpr-KFold{kfold}-F{int(kfold_index)}'
            else:
                # 보편적 랜덤 분할 (train/val/test 비율)
                try:
                    idx_trainval, idx_test = train_test_split(
                        idx_all, test_size=test_size, random_state=rng_seed,
                        stratify=y_all)
                except Exception:
                    idx_trainval, idx_test = train_test_split(
                        idx_all, test_size=test_size, random_state=rng_seed,
                        stratify=None)
                # 남은 부분에서 val 추출 (비율은 남은 크기 기준)
                remain = 1.0 - float(test_size)
                val_ratio_in_trainval = float(val_size) / max(remain, 1e-8)
                val_ratio_in_trainval = min(max(val_ratio_in_trainval, 0.0), 0.99)
                try:
                    idx_train, idx_val = train_test_split(
                        idx_trainval, test_size=val_ratio_in_trainval,
                        random_state=None if rng_seed is None else (rng_seed + 1),
                        stratify=y_all[idx_trainval])
                except Exception:
                    idx_train, idx_val = train_test_split(
                        idx_trainval, test_size=val_ratio_in_trainval,
                        random_state=None if rng_seed is None else (rng_seed + 1),
                        stratify=None)
                self.idx_train, self.idx_val, self.idx_test = np.array(idx_train), np.array(idx_val), np.array(idx_test)
                self.name = 'Pyg2Dpr-RandomSplit'
        print("train val test lengths:",len(self.idx_train),len(self.idx_val),len(self.idx_test))

class Transd2Ind:
    # transductive setting to inductive setting

    def __init__(self, dpr_data, keep_ratio):
        idx_train, idx_val, idx_test = dpr_data.idx_train, dpr_data.idx_val, dpr_data.idx_test
        adj, features, labels = dpr_data.adj, dpr_data.features, dpr_data.labels
        self.nclass = labels.max()+1
        self.adj, self.features, self.labels = adj, features, labels
        self.idx_train = np.array(idx_train)
        self.idx_val = np.array(idx_val)
        self.idx_test = np.array(idx_test)

        if keep_ratio < 1:
            idx_train, _ = train_test_split(idx_train,
                                            random_state=None,
                                            train_size=keep_ratio,
                                            test_size=1-keep_ratio,
                                            stratify=labels[idx_train])

        self.adj_train = adj[np.ix_(idx_train, idx_train)]
        self.adj_val = adj[np.ix_(idx_val, idx_val)]
        self.adj_test = adj[np.ix_(idx_test, idx_test)]
        print('size of adj_train:', self.adj_train.shape)
        print('#edges in adj_train:', self.adj_train.sum())

        self.labels_train = labels[idx_train]
        self.labels_val = labels[idx_val]
        self.labels_test = labels[idx_test]

        self.feat_train = features[idx_train]
        self.feat_val = features[idx_val]
        self.feat_test = features[idx_test]
        
import torch.sparse as ts
from typing import List, Optional, Tuple, Union
from torch import Tensor
from torch.nn import LSTM
from torch_scatter import scatter_add
from torch_sparse import SparseTensor, fill_diag, matmul, mul
from torch_sparse import sum as sparsesum
from torch_sparse import SparseTensor, matmul

from torch_geometric.nn.inits import zeros
from torch_geometric.utils import add_remaining_self_loops
from torch_geometric.utils.num_nodes import maybe_num_nodes


@torch.jit._overload
def gcn_norm(edge_index, edge_weight=None, num_nodes=None, improved=False,
             add_self_loops=True, flow="source_to_target", dtype=None):
    # type: (Tensor, OptTensor, Optional[int], bool, bool, str, Optional[int]) -> PairTensor  # noqa
    pass


@torch.jit._overload
def gcn_norm(edge_index, edge_weight=None, num_nodes=None, improved=False,
             add_self_loops=True, flow="source_to_target", dtype=None):
    # type: (SparseTensor, OptTensor, Optional[int], bool, bool, str, Optional[int]) -> SparseTensor  # noqa
    pass


def gcn_norm(edge_index, edge_weight=None, num_nodes=None, improved=False,
             add_self_loops=True, flow="source_to_target", dtype=None):

    fill_value = 2. if improved else 1.

    if isinstance(edge_index, SparseTensor):
        assert flow in ["source_to_target"]
        adj_t = edge_index
        if not adj_t.has_value():
            adj_t = adj_t.fill_value(1., dtype=dtype)
        if add_self_loops:
            adj_t = fill_diag(adj_t, fill_value)
        deg = sparsesum(adj_t, dim=1)
        deg_inv_sqrt = deg.pow_(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0.)
        adj_t = mul(adj_t, deg_inv_sqrt.view(-1, 1))
        adj_t = mul(adj_t, deg_inv_sqrt.view(1, -1))
        return adj_t

    else:
        assert flow in ["source_to_target", "target_to_source"]
        num_nodes = maybe_num_nodes(edge_index, num_nodes)

        if edge_weight is None:
            edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                     device=edge_index.device)

        if add_self_loops:
            edge_index, tmp_edge_weight = add_remaining_self_loops(
                edge_index, edge_weight, fill_value, num_nodes)
            assert tmp_edge_weight is not None
            edge_weight = tmp_edge_weight

        row, col = edge_index[0], edge_index[1]
        idx = col if flow == "source_to_target" else row
        deg = scatter_add(edge_weight, idx, dim=0, dim_size=num_nodes)
        deg_inv_sqrt = deg.pow_(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
        return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    

def get_cos_sim(feature1,feature2):
    num = torch.dot(feature1, feature2)  
    denom = torch.linalg.norm(feature1) * torch.linalg.norm(feature2)  
    return num / denom if denom != 0 else 0


def mask_to_index(index, size):
    # Accepts boolean masks (1D or 2D with multiple splits) or integer indices
    if torch.is_tensor(index):
        index = index.cpu().numpy()
    if isinstance(index, np.ndarray):
        # Boolean mask(s)
        if index.dtype == np.bool_ or index.dtype == bool:
            if index.ndim == 1:
                return np.where(index)[0]
            elif index.ndim == 2:
                # If multiple splits are provided as columns, pick the first split by default
                return np.where(index[:, 0])[0]
        # Integer indices
        if np.issubdtype(index.dtype, np.integer):
            if index.ndim == 1:
                return index
            elif index.ndim == 2 and index.shape[1] == 1:
                return index[:, 0]
            else:
                return index.reshape(-1)
    # Fallback to numpy advanced indexing
    all_idx = np.arange(size)
    return all_idx[index]


def index_to_mask(index, size):
    mask = torch.zeros((size, ), dtype=torch.bool)
    mask[index] = 1
    return mask


class DistillKL(nn.Module):
    """Distilling the Knowledge in a Neural Network"""
    def __init__(self, T):
        super(DistillKL, self).__init__()
        self.T = T

    def forward(self, y_s, y_t):
        p_s = F.log_softmax(y_s/self.T, dim=1)
        p_t = F.softmax(y_t/self.T, dim=1)
        loss = F.kl_div(p_s, p_t, size_average=False) * (self.T**2) / y_s.shape[0]
        return loss
        

def match_loss(gw_syn, gw_real, args, device):
    dis = torch.tensor(0.0).to(device)

    if args.dis_metric == 'ours':

        for ig in range(len(gw_real)):
            gwr = gw_real[ig]
            gws = gw_syn[ig]
            dis += distance_wb(gwr, gws)

    elif args.dis_metric == 'mse':
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape((-1)))
            gw_syn_vec.append(gw_syn[ig].reshape((-1)))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = torch.sum((gw_syn_vec - gw_real_vec)**2)

    elif args.dis_metric == 'cos':
        gw_real_vec = []
        gw_syn_vec = []
        for ig in range(len(gw_real)):
            gw_real_vec.append(gw_real[ig].reshape((-1)))
            gw_syn_vec.append(gw_syn[ig].reshape((-1)))
        gw_real_vec = torch.cat(gw_real_vec, dim=0)
        gw_syn_vec = torch.cat(gw_syn_vec, dim=0)
        dis = 1 - torch.sum(gw_real_vec * gw_syn_vec, dim=-1) / (torch.norm(gw_real_vec, dim=-1) * torch.norm(gw_syn_vec, dim=-1) + 0.000001)

    else:
        exit('DC error: unknown distance function')

    return dis


def distance_wb(gwr, gws):
    shape = gwr.shape

    # TODO: output node!!!!
    if len(gwr.shape) == 2:
        gwr = gwr.T
        gws = gws.T

    if len(shape) == 4: # conv, out*in*h*w
        gwr = gwr.reshape(shape[0], shape[1] * shape[2] * shape[3])
        gws = gws.reshape(shape[0], shape[1] * shape[2] * shape[3])
    elif len(shape) == 3:  # layernorm, C*h*w
        gwr = gwr.reshape(shape[0], shape[1] * shape[2])
        gws = gws.reshape(shape[0], shape[1] * shape[2])
    elif len(shape) == 2: # linear, out*in
        tmp = 'do nothing'
    elif len(shape) == 1: # batchnorm/instancenorm, C; groupnorm x, bias
        gwr = gwr.reshape(1, shape[0])
        gws = gws.reshape(1, shape[0])
        return 0

    dis_weight = torch.sum(1 - torch.sum(gwr * gws, dim=-1) / (torch.norm(gwr, dim=-1) * torch.norm(gws, dim=-1) + 0.000001))
    dis = dis_weight
    return dis


def calc_f1(y_true, y_pred,is_sigmoid):
    if not is_sigmoid:
        y_pred = np.argmax(y_pred, axis=1)
    else:
        y_pred[y_pred > 0.5] = 1
        y_pred[y_pred <= 0.5] = 0
    return metrics.f1_score(y_true, y_pred, average="micro"), metrics.f1_score(y_true, y_pred, average="macro")

def evaluate(output, labels, args):
    data_graphsaint = ['yelp', 'ppi', 'ppi-large', 'flickr', 'reddit', 'amazon']
    if args.dataset in data_graphsaint:
        labels = labels.cpu().numpy()
        output = output.cpu().numpy()
        if len(labels.shape) > 1:
            micro, macro = calc_f1(labels, output, is_sigmoid=True)
        else:
            micro, macro = calc_f1(labels, output, is_sigmoid=False)
        print("Test set results:", "F1-micro= {:.4f}".format(micro),
                "F1-macro= {:.4f}".format(macro))
    else:
        loss_test = F.nll_loss(output, labels)
        acc_test = accuracy(output, labels)
        print("Test set results:",
              "loss= {:.4f}".format(loss_test.item()),
              "accuracy= {:.4f}".format(acc_test.item()))
    return


from torchvision import datasets, transforms

def regularization(adj, x, eig_real=None):
    # fLf
    loss = 0
    # loss += torch.norm(adj, p=1)
    loss += feature_smoothing(adj, x)
    return loss

def maxdegree(adj):
    n = adj.shape[0]
    return F.relu(max(adj.sum(1))/n - 0.5)

def sparsity2(adj):
    n = adj.shape[0]
    loss_degree = - torch.log(adj.sum(1)).sum() / n
    loss_fro = torch.norm(adj) / n
    return 0 * loss_degree + loss_fro

def sparsity(adj):
    n = adj.shape[0]
    thresh = n * n * 0.01
    return F.relu(adj.sum()-thresh)
    # return F.relu(adj.sum()-thresh) / n**2

def feature_smoothing(adj, X):
    adj = (adj.t() + adj)/2
    rowsum = adj.sum(1)
    r_inv = rowsum.flatten()
    D = torch.diag(r_inv)
    L = D - adj

    r_inv = r_inv  + 1e-8
    r_inv = r_inv.pow(-1/2).flatten()
    r_inv[torch.isinf(r_inv)] = 0.
    r_mat_inv = torch.diag(r_inv)
    # L = r_mat_inv @ L
    L = r_mat_inv @ L @ r_mat_inv

    XLXT = torch.matmul(torch.matmul(X.t(), L), X)
    loss_smooth_feat = torch.trace(XLXT)
    # loss_smooth_feat = loss_smooth_feat / (adj.shape[0]**2)
    return loss_smooth_feat

def row_normalize_tensor(mx):
    rowsum = mx.sum(1)
    r_inv = rowsum.pow(-1).flatten()
    # r_inv[torch.isinf(r_inv)] = 0.
    r_mat_inv = torch.diag(r_inv)
    mx = r_mat_inv @ mx
    return mx


def loss_fn_kd(logits, logits_t):
    """This is the function of computing the soft target loss by using soft labels

    Args:
        logits (torch.Tensor): predictions of the student
        logits_t (torch.Tensor): logits generated by the teacher

    Returns:
        tuple: a tuple containing the soft target loss and the soft labels
    """

    loss_fn = nn.BCEWithLogitsLoss()

    # generate soft labels from logits
    labels_t = torch.where(logits_t > 0.0, 
                        torch.ones(logits_t.shape).to(logits_t.device), 
                        torch.zeros(logits_t.shape).to(logits_t.device)) 
    loss = loss_fn(logits, labels_t)

    return loss, labels_t