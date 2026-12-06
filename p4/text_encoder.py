import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight']   # [49408,512]，词表 49408 个词
        self.position = weights['positional_embedding']      # [77,512]，一句话最多 77 个 token
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            # 文本塔是 8 个头，图像塔是 12 个头，这里别顺手抄错
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']         # [512,512]

    def embed(self, tokens):
        """课程给的：查词向量，再加上每个位置的编码。"""
        words = self.embedding[tokens]                       # [B,77,512]
        return words + self.position

    def __call__(self, tokens):
        """TODO-07：取 EOT 位置的向量，输出单位长度的文本特征 [B,512]。"""
        x = self.embed(tokens)

        # 12 层 Transformer。文本这里必须开 causal，
        # 不然 EOT 会"看到"它后面的 PAD，句子的表示就被污染了。
        for block in self.blocks:
            x = block(x, causal=True)

        x = self.post_norm(x)

        # 找每条样本第一个 EOT（token 49407）的位置。
        # EOT 是词表里最大的 id，句子正常结束时都会带上它。
        eot_positions = []
        for row in tokens:
            position = len(row) - 1        # 兜底：万一没找到，就取最后一个位置
            for index, token in enumerate(row):
                if int(token) == 49407:
                    position = index
                    break
            eot_positions.append(position)
        eot_positions = np.array(eot_positions, dtype='int64')

        # 把每条样本 EOT 那一行的特征取出来，堆成 [B,512]
        output = np.stack([x[i, eot_positions[i], :] for i in range(x.shape[0])])

        # text_projection 本身就是 [in,out]，不要转置（跟 QKV 那边的约定相反）
        output = output @ self.projection

        # L2 归一化，跟图像向量放到同一把尺子上，后面才能直接算余弦相似度
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))
        lengths[lengths < 1e-12] = 1e-12
        return output / lengths
