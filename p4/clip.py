import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """课程给的：只加载微调过的 OpenCLIP 参数，以及原来的 BPE 合并表。"""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        """一张图片 -> 512 维的单位向量。"""
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        """一句英文 -> 512 维的单位向量。"""
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08：算图文相似度矩阵，形状 [N,M]。"""
        # 两边都做过 L2 归一化了，所以点积就等于余弦相似度，不用再除模长。
        # 文本矩阵转置一下，[N,512] @ [512,M] 正好得到 [N,M]。
        transposed = texts.T
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09：两个检索方向的交叉熵求平均。"""
        # 一批 B 对图文，先算出 B×B 的相似度矩阵
        cosine = self.similarity(images, texts)

        # logit_scale 存的是对数，要 exp 一下才是真正的缩放系数
        scale = np.exp(self.weights['logit_scale'])
        logits = cosine * scale

        # CLIP 是双向对比：图找文、文找图，两个方向都要算。
        # 不管哪个方向，第 i 行的正确答案都在第 i 列。
        losses = []
        for direction in (logits, logits.T):
            # 先减每行最大值，exp 才不会溢出（数值稳定）
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # 每行的分母：所有候选的 exp 之和
            row_sums = np.exp(shifted).sum(axis=1)

            # 交叉熵 = log(sum(exp)) - 正确那格的分数
            row_losses = []
            for i in range(shifted.shape[0]):
                row_losses.append(math.log(float(row_sums[i])) - float(shifted[i, i]))

            # 这一方向 B 个样本取平均
            losses.append(float(np.mean(row_losses)))

        # 两个方向再取平均，返回一个 Python 浮点数
        return float((losses[0] + losses[1]) / 2.0)

    def rank(self, scores):
        """课程给的：按分数降序排，返回下标（从 0 开始）。"""
        order = list(range(len(scores)))
        order.sort(key=lambda index: -float(scores[index]))
        return np.array(order, dtype='int64')
