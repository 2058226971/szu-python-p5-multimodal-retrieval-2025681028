import math
import numpy as np


class LayerNorm:
    """课程给的：对每个 token 的特征做归一化，输入输出都是 [B,L,D]。"""

    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        # 先把特征减均值、除以标准差，拉回差不多的尺度。
        # 分母里加 1e-5 纯粹是防止方差为 0 的时候除零炸掉。
        mean = x.mean(axis=-1, keepdims=True)                       # [B,L,1]，留着维度方便广播
        centered = x - mean                                         # [B,L,D]
        variance = (centered * centered).mean(axis=-1, keepdims=True)
        normalized = centered / np.sqrt(variance + 1e-5)
        # 别忘了乘可学习的 scale、加 bias，这两个值是从权重文件里读出来的
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        # OpenCLIP 把 Q/K/V 三个投影打包在一个矩阵里，所以形状是 [3D, D]
        self.qkv_weight = weights[prefix + '.in_proj_weight']
        self.qkv_bias = weights[prefix + '.in_proj_bias']        # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight']   # [D, D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads    # 768/12=64，512/8 也是 64

    def split_heads(self, x):
        """TODO-02：把 D 维拆成 H 个头，每头 64 维（图像 768/12，文本 512/8）。"""
        # 先把"头"这个轴切出来，再挪到 token 前面。
        # 这样后面每个头各算各的注意力，互不干扰。
        split = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)  # [B,L,H,64]
        return split.transpose(0, 2, 1, 3)                                     # [B,H,L,64]

    def __call__(self, x, causal=False):
        """TODO-03：算多头注意力，输入输出都是 [B,L,D]。"""
        # 一次线性变换同时拿到 Q、K、V。注意 OpenCLIP 存的权重是 [out,in]，
        # 所以要转置一下再乘；我一开始直接乘，结果全对不上。
        projected = x @ self.qkv_weight.T + self.qkv_bias         # [B,L,D] -> [B,L,3D]
        q, k, v = np.split(projected, 3, axis=-1)                  # 三个都是 [B,L,D]

        # Q、K、V 都按头拆开
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # K 转置一下才能跟 Q 做内积。除以 sqrt(64) 是因为分数太大时
        # softmax 会挤成 one-hot，训练不稳定。
        k = k.transpose(0, 1, 3, 2)                                # [B,H,64,L]
        scores = (q @ k) / math.sqrt(self.head_dim)                # [B,H,L,L]

        # 这个 checkpoint 没有 padding mask；文本那边靠因果掩码挡住"未来"的 token。
        # 也就是第 i 个位置只能看 0..i，后面的全设成很大的负数，exp 之后就接近 0。
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # softmax 老套路：先减每行最大值保证数值稳定，exp 完再除以行和
        scores = scores - scores.max(axis=-1, keepdims=True)       # [B,H,L,1]
        weights = np.exp(scores)                                   # [B,H,L,L]
        weights = weights / weights.sum(axis=-1, keepdims=True)

        # 用这些概率给 V 加权求和，再把 H 个头拼回 D 维，最后过一遍输出投影
        attended = weights @ v                                     # [B,H,L,64]
        attended = attended.transpose(0, 2, 1, 3)                  # [B,L,H,64]
        merged = attended.reshape(x.shape[0], x.shape[1], self.width)  # [B,L,D]
        return merged @ self.out_weight.T + self.out_bias


class GELU:
    def __call__(self, x):
        """课程给的：用 math.erf 精确复现 OpenCLIP 的 GELU，没用近似公式。"""
        # 这里故意用 Python 循环，是为了和教师实现逐位对齐；换成向量化会有微小误差。
        values = x.reshape(-1)
        activated = []
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)
        # GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    """一层 Transformer：注意力 + MLP，两条支路都带 LayerNorm 和残差。"""

    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix + '.ln_1.weight'], weights[prefix + '.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix + '.ln_2.weight'], weights[prefix + '.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix + '.attn', heads)
        self.fc1_weight = weights[prefix + '.mlp.c_fc.weight']    # [4D, D]
        self.fc1_bias = weights[prefix + '.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix + '.mlp.c_proj.weight']  # [D, 4D]
        self.fc2_bias = weights[prefix + '.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04：把注意力、MLP 和两条残差接起来。"""
        # 标准的 pre-norm：先归一化再进注意力，输出加回原输入
        y = self.norm1(x)
        y = self.attention(y, causal=causal)
        x = x + y                          # 第一条残差

        # MLP 这边是 D -> 4D -> D，中间夹一个 GELU
        y = self.norm2(x)
        y = y @ self.fc1_weight.T + self.fc1_bias    # [B,L,D] -> [B,L,4D]
        y = self.gelu(y)
        y = y @ self.fc2_weight.T + self.fc2_bias    # [B,L,4D] -> [B,L,D]
        return x + y                       # 第二条残差


class ImageEncoder:
    def __init__(self, weights):
        # 把卷积核拉平成矩阵 [768,3,32,32] -> [768,3072]，patchify 以后直接矩阵乘就行
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        # 50 = 1 个 CLS + 49 个 patch，位置编码是学出来的，不是算出来的
        self.position = weights['visual.positional_embedding']
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                   # [768,512]

    def patchify(self, images):
        """TODO-01：把 [B,3,224,224] 切成 49 个 32x32 的 patch，输出 [B,49,3072]。"""
        # 224 / 32 = 7，所以就是 7×7 个小块。
        # 下面这个 reshape 看着绕，其实就是把"第几行、第几列"从像素维度里拆出来。
        grid = images.reshape(images.shape[0], 3, 7, 32, 7, 32)

        # 把 patch 的行列挪到像素前面，顺序才是从上到下、从左到右
        grid = grid.transpose(0, 2, 4, 1, 3, 5)                    # [B,7,7,3,32,32]

        # 每个 patch 摊平成 3*32*32=3072 个数
        return grid.reshape(images.shape[0], 49, 3072)

    def embed(self, images):
        """TODO-05：拼出视觉 token 并加上位置编码，输出 [B,50,768]。"""
        patches = self.patchify(images)                             # [B,49,3072]

        # 线性投影到 768 维。原始卷积没有 bias，权重还是 [out,in]，所以转置
        patch_tokens = patches @ self.patch_weight.T               # [B,49,768]

        # CLS 只有一个，复制 B 份，跟每个 patch 拼在一起
        cls = np.tile(self.cls, (images.shape[0], 1, 1))           # [B,1,768]
        tokens = np.concatenate([cls, patch_tokens], axis=1)       # [B,50,768]

        # 加上位置编码，模型才知道每个 patch 在原图的哪个位置
        return tokens + self.position

    def __call__(self, images):
        """TODO-06：输出单位长度的图像向量 [B,512]。"""
        x = self.embed(images)                                     # [B,50,768]
        x = self.pre_norm(x)

        # 12 层 Transformer；图像这边不做 causal，所有 patch 互相可见
        for block in self.blocks:
            x = block(x)

        # 取第 0 个 token，也就是 CLS，用它代表整张图
        cls = x[:, 0, :]                                           # [B,768]

        # visual.proj 本来就是 [in,out]，这里千万别转置（跟上面的卷积权重相反）
        output = self.post_norm(cls) @ self.projection             # [B,512]

        # 最后做 L2 归一化，这样后面点积就是余弦相似度了
        lengths = np.sqrt((output * output).sum(axis=-1, keepdims=True))
        lengths[lengths < 1e-12] = 1e-12    # 防止零向量除零
        return output / lengths
