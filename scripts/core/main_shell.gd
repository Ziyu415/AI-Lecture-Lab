extends Control
## Main presentation shell: Multi-Act switcher (Act I & Act II live; Acts III-V + DLCs in roadmap),
## compact responsive top bar (zero overflow at 1280x720+), Display/Resolution dialog, and FormulaDock.

const ACTS: Array = [
	{
		"name": "第一幕 · 基础与信息论",
		"short": "第一幕",
		"labs": [
			{
				"id": "lab_01",
				"short": "1.1 拟合",
				"title": "1.1 监督学习 · 最小二乘、泛化与正则化",
				"scene": "res://scenes/labs/lab_01_supervised.tscn",
				"guide_title": "本节导览 · 监督学习与泛化",
				"guide_summary": "理解机器学习如何从样本中找规律，以及为什么「训练集误差=0」反而可能是灾难。",
				"guide_detail": "[b][color=#38BDF8]一、本节要讲明白的核心问题[/color][/b]\n监督学习不是让模型死记硬背见过的点，而是从带标签样本里总结出能应对[b]未见新数据[/b]的规律。\n\n[b][color=#FBBF24]二、数学直觉[/color][/b]\n• [b]最小二乘[/b]：让所有样本误差平方方块的总面积最小。\n• [b]过拟合[/b]：当多项式阶数过高时，曲线会用极大的正负权重剧烈弯曲穿过每一个训练点，但在测试点上误差飙升。\n• [b]L2 正则化[/b]：在损失里加上 λ‖w‖²，主动惩罚过大的权重，用一点训练误差换取平滑稳健的泛化能力。\n\n[b][color=#34D399]三、推荐课堂演示顺序[/color][/b]\n1. 选中「正弦带噪」预设，展示阶数 d=1 时的欠拟合。\n2. 按 [b]Space[/b] 或拖动阶数到 d=3（刚好贴合），再拉到 d=8 观察测试 MSE 爆炸。\n3. 缓慢增大 L2 正则 λ，让学生亲眼看到震荡曲线被重新拉平滑。"
			},
			{
				"id": "lab_02",
				"short": "1.2 梯度",
				"title": "1.2 优化之术 · 3D 损失曲面、学习率与优化器",
				"scene": "res://scenes/labs/lab_02_gradient_3d.tscn",
				"guide_title": "本节导览 · 梯度下降与优化器",
				"guide_summary": "把训练过程可视化成「在 3D 损失地形上寻找最低山谷」，对比 SGD、Momentum 与 Adam。",
				"guide_detail": "[b][color=#38BDF8]一、把抽象参数变成 3D 地形[/color][/b]\n每一个参数组合 (w, b) 都对应一个误差高度 L(w, b)。训练模型，本质上就是蒙着眼睛站在山坡上，靠脚下的坡度一步步走向谷底。\n\n[b][color=#FBBF24]二、三大优化器差异[/color][/b]\n• [color=#38BDF8][b]SGD[/b][/color]：只看当前脚下坡度 -∇L，遇到狭长峡谷时会在陡峭崖壁间来回反弹。\n• [color=#FBBF24][b]Momentum[/b][/color]：给小球加上质量与惯性，横向震荡相互抵消，沿谷底方向持续加速。\n• [color=#34D399][b]Adam[/b][/color]：同时统计梯度的一阶矩与二阶矩，为每个参数自适应缩放步长，陡坡缩步、缓坡加速。\n\n[b][color=#34D399]三、推荐课堂演示顺序[/color][/b]\n1. 先在「线性回归真实碗」点击自动下降，看 3D 小球滚落与 2D 直线旋转完全同步。\n2. 切到「狭长峡谷」并调高学习率 η，演示 SGD 剧烈震荡而 Adam 稳步入谷。\n3. 切到「非凸多峰」改变初始点 (w₀, b₀)，演示局部极小值与鞍点。"
			},
			{
				"id": "lab_03a",
				"short": "1.3 激活",
				"title": "1.3 激活函数全景 · 曲线形态、导数饱和与深层梯度存活",
				"scene": "res://scenes/labs/lab_03a_activations.tscn",
				"guide_title": "本节导览 · 激活函数全景",
				"guide_summary": "系统对比三代 6 种核心激活函数（Sigmoid / Tanh / ReLU / LeakyReLU / GELU / SiLU）的曲线、导数与 10 层梯度存活。",
				"guide_detail": "[b][color=#38BDF8]一、三代激活函数演进[/color][/b]\n• [b]Sigmoid / Tanh[/b]：早期概率/零中心挤压，但饱和区导数逼近 0，10 层连乘后梯度彻底蒸发。\n• [b]ReLU / Leaky ReLU[/b]：正半轴导数恒为 1，打开深度网络大门；Leaky ReLU 修复负半轴死神经元。\n• [b]GELU / SiLU (SwiGLU)[/b]：现代 ViT 与 Llama / Qwen / DeepSeek 标配，平滑无折点且梯度流动极佳。\n\n[b][color=#34D399]二、课堂互动亮点[/color][/b]\n在画布上左右拖动探针 x：同步观察上方切线斜率、下方导数高度 f'(x) 与右侧 10 层梯度存活柱状图！"
			},
			{
				"id": "lab_03",
				"short": "1.4 折叠",
				"title": "1.4 非线性与空间折叠 · 为什么深度网络必须有非线性",
				"scene": "res://scenes/labs/lab_03_nonlinearity.tscn",
				"guide_title": "本节导览 · 非线性与空间折叠",
				"guide_summary": "直观证明「没有激活函数，100 层也等于 1 层」，并亲眼看见隐藏层如何折叠空间。",
				"guide_detail": "[b][color=#38BDF8]一、为什么线性叠加没有深度？[/color][/b]\n如果隐藏层只做矩阵乘法而不加激活函数 σ，那么 W₂(W₁x) = (W₂W₁)x，本质上仍然只是一次线性仿射变换——它只能拉伸和旋转网格，永远无法把直线变弯。\n\n[b][color=#FBBF24]二、深度学习的几何本质[/color][/b]\n加上 [b]Tanh / ReLU / Sigmoid[/b] 等非线性激活后，每一层都在弯曲、捏合或折叠输入空间。当同心圆或 XOR 被折叠到隐藏特征空间 (h₁, h₂) 时，原本缠绕的两类点被彻底分开，[b]最后一层只需画一条普通直线就能完美切分！[/b]\n\n[b][color=#34D399]三、推荐课堂演示顺序[/color][/b]\n1. 选「同心圆环」+「Linear 无激活」快速训练，观察网格保持笔直、准确率卡在 ~56%。\n2. 切换为「Tanh」或「ReLU」再次训练，准确率直达 100%。\n3. 按 [b]Space[/b] 播放右侧空间折叠动画，看内圈点如何被“掀”到直线的另一侧。"
			},
			{
				"id": "lab_04",
				"short": "1.5 反传",
				"title": "1.5 反向传播 · 前向信号流、链式法则与权重更新",
				"scene": "res://scenes/labs/lab_04_backprop.tscn",
				"guide_title": "本节导览 · 神经网络与反向传播",
				"guide_summary": "把一次完整训练拆成「前向 → 算错 → 反向传梯度 → 更新权重」四个可视化节拍。",
				"guide_detail": "[b][color=#38BDF8]一、一次训练循环到底发生了什么？[/color][/b]\n1. [color=#38BDF8][b]前向传播[/b][/color]：输入信号从左向右逐层加权求和再过激活函数，得到最终预测 ŷ。\n2. [color=#FB7185][b]计算误差[/b][/color]：比较预测 ŷ 与真实标签 y，算出损失 L = ½(ŷ - y)²。\n3. [color=#FBBF24][b]反向传播[/b][/color]：利用微积分[b]链式法则[/b]，从输出层往输入层反向扫描一次，把“输出错多少”的责任精确分摊给全网每一根权重连边 ∂L/∂w。\n4. [color=#34D399][b]权重更新[/b][/color]：全网每根连边同步执行 w ← w - η · ∂L/∂w。\n\n[b][color=#34D399]二、推荐课堂演示顺序[/color][/b]\n1. 连续按 [b]Space[/b] 慢速走完四步，观察青色前向脉冲与金色反向脉冲的方向差异。\n2. 点击图中任意一根连边，用右侧「链式法则显微镜」核对三个乘子的真实数值。\n3. 开启「自动学习循环」并勾选底部量化指标曲线，观察每轮完整动画如何把 Loss 一步步压低至 0。"
			},
			{
				"id": "lab_05",
				"short": "1.6 散度",
				"title": "1.6 信息论桥梁 · 交叉熵、KL/JS 散度与 Wasserstein 距离",
				"scene": "res://scenes/labs/lab_05_divergence.tscn",
				"guide_title": "本节导览 · 概率分布与散度",
				"guide_summary": "从点误差升级到分布距离：直观对比 Forward/Reverse KL 不对称性与 JS 梯度消失。",
				"guide_detail": "[b][color=#38BDF8]一、为什么需要「分布之间的距离」？[/color][/b]\n现代深度学习（分类、VAE、GAN、LLM 预训练、知识蒸馏、对齐）学的都不是单个数字，而是[b]概率分布[/b]。\n\n[b][color=#FBBF24]二、本节三大震撼直觉[/color][/b]\n1. [b]交叉熵 = 真实熵 + Forward KL[/b]：因此分类与 LLM 预测下一个 Token 本质都在最小化 Forward KL。\n2. [b]KL 的不对称性[/b]：面对双峰分布 P，Forward KL 强迫 Q 拉宽盖住双峰（容易模糊），Reverse KL 强迫 Q 缩进单峰（精准但丢多样性）。\n3. [b]无重叠时的梯度灾难[/b]：把 Q 拉离 P，KL 爆炸、JS 卡死在 0.693 梯度归零，唯独 Wasserstein（推土机距离）依然平滑指向目标。\n\n[b][color=#34D399]三、推荐课堂演示顺序[/color][/b]\n在「① 双峰分布」下连续按 [b]Space[/b]，一键依次演示 Forward KL → Reverse KL → 无重叠灾难。"
			},
			{
				"id": "lab_05b",
				"short": "1.7 聚类",
				"title": "1.7 无监督学习 · K-Means 聚类与 PCA 主成分降维",
				"scene": "res://scenes/labs/lab_05b_unsupervised.tscn",
				"guide_title": "本节导览 · 无监督聚类与降维",
				"guide_summary": "无需标签也能发现数据结构：亲手体验 K-Means Voronoi 迭代与 PCA 旋转投影等价性。",
				"guide_detail": "[b][color=#38BDF8]一、两大经典无监督工具[/color][/b]\n• [b]K-Means 聚类[/b]：通过「分配最近质心 ↔ 移动质心到均值」两步交替，把高维特征（如病理切片 Patch、单细胞表征）自动聚为 K 组。\n• [b]PCA 主成分分析[/b]：在画布上旋转投影轴 u，直观验证勾股定理——[color=#38BDF8]轴上投影方差最大[/color]的瞬间，恰好也是[color=#FB7185]垂直重构误差最小[/color]的瞬间！\n\n[b][color=#34D399]二、课堂互动建议[/color][/b]\n在 K-Means 下切换「③ 同心环陷阱」展示线性 Voronoi 边界的局限；在 PCA 下手动转轴后按 [b]Space[/b] 一键对齐第一主成分 PC1。"
			}
		]
	},
	{
		"name": "第二幕 · 空间、序列与生成",
		"short": "第二幕",
		"labs": [
			{
				"id": "lab_06",
				"short": "2.1 CNN",
				"title": "2.1 卷积神经网络 · 局部感受野、权重共享与池化",
				"scene": "res://scenes/labs/lab_06_cnn.tscn",
				"guide_title": "本节导览 · 卷积神经网络 CNN",
				"guide_summary": "直观演示 3×3 卷积核如何滑动提取边缘与病灶斑点，以及 ReLU 和最大池化的作用。",
				"guide_detail": "[b][color=#38BDF8]一、为什么图像不能直接拉平喂给全连接层？[/color][/b]\n全连接层会破坏像素的二维空间邻近关系，且参数量随分辨率平方爆炸。CNN 引入两大归纳偏置：[b]局部感受野[/b]与[b]权重共享[/b]（平移等变性）——同一个 3×3 滤镜扫遍全图，无论病灶出现在左上还是右下都能被同一套权重检出！\n\n[b][color=#FBBF24]二、推荐课堂演示顺序[/color][/b]\n1. 在「模拟医学结节」切片上切换不同卷积核（垂直边缘 → 斑点检测 LoG），观察结节位置在特征图上被瞬间点亮。\n2. 点击「▶ 自动扫描」或悬停输出特征图任意格子，核对 9 格逐元素乘加过程。\n3. 勾选 ReLU 与 2×2 最大池化，感受非线性截断与空间降采样。"
			},
			{
				"id": "lab_07",
				"short": "2.2 RNN/LSTM",
				"title": "2.2 序列模型 · 时间步展开、梯度消失与 LSTM 细胞高速公路",
				"scene": "res://scenes/labs/lab_07_rnn_lstm.tscn",
				"guide_title": "本节导览 · RNN 与 LSTM 门控机制",
				"guide_summary": "把循环神经网络按时间步展开，亲眼看到梯度如何随连乘指数消失，以及 LSTM 如何修建加法高速通道。",
				"guide_detail": "[b][color=#38BDF8]一、序列建模的核心难题：长程依赖[/color][/b]\n在电子病历或长句中，第 1 步出现的关键信息（如「青霉素过敏」）往往要在第 10 步才决定输出。普通 RNN 在反向传播时必须把循环权重 W_h 连乘 T 次：若 |W_h|<1 梯度指数归零（[color=#FB7185]梯度消失[/color]），若 |W_h|>1 梯度指数失控（[color=#FBBF24]梯度爆炸[/color]）。\n\n[b][color=#34D399]二、LSTM 的绝妙解法[/color][/b]\nLSTM 在上方架设一条[color=#34D399][b]细胞状态高速公路 C_t[/b][/color]，用加法更新取代连乘非线性挤压；当遗忘门 f_t ≈ 0.95 时，早期记忆与反向梯度都能几乎无损地穿越长序列！"
			},
			{
				"id": "lab_08",
				"short": "2.3 VAE",
				"title": "2.3 变分自编码器 VAE · 潜空间连续性、KL 约束与重参数化",
				"scene": "res://scenes/labs/lab_08_vae.tscn",
				"guide_title": "本节导览 · 变分自编码器 VAE",
				"guide_summary": "拖动 β 观察普通 AE 为何在潜空间留下死区空洞，而 VAE 的 KL 项如何把潜空间拉成连续可插值的流形。",
				"guide_detail": "[b][color=#38BDF8]一、从自编码器到生成模型的关键一跃[/color][/b]\n普通自编码器（β=0）只追求重建精准，会把不同类别编码到相距极远的孤岛上，孤岛之间的空白区域解码出来全是无意义乱码。\n\n[b][color=#FBBF24]二、VAE 的两大法宝[/color][/b]\n1. [b]KL 先验拉扯（衔接 1.5）[/b]：把每个样本编码成分布 q(z|x)=N(μ, σ²)，用 β·D_KL(q‖N(0,I)) 像橡皮筋一样把所有云团拉回原点填满空洞。\n2. [b]重参数化技巧 z = μ + σ ⊙ ε[/b]：把不可导的随机采样挪到外部噪声 ε，让反向传播梯度顺畅穿过 μ 和 σ。\n\n[b][color=#34D399]三、推荐课堂演示[/color][/b]\n在潜空间画布上任意点击/拖动采样点 z，或按 [b]Space[/b] 观察不同病灶形态之间的平滑连续变形！"
			},
			{
				"id": "lab_09",
				"short": "2.4 GAN",
				"title": "2.4 生成对抗网络 GAN · 生成器与判别器博弈、纳什均衡与模态坍缩",
				"scene": "res://scenes/labs/lab_09_gan.tscn",
				"guide_title": "本节导览 · 生成对抗网络 GAN",
				"guide_summary": "实时运行真实的 G 与 D 交替训练，亲眼看 D(x) 如何给出梯度推力把假分布推进真分布并抵达 0.5 均衡。",
				"guide_detail": "[b][color=#38BDF8]一、没有显式概率密度也能生成数据[/color][/b]\nGAN 不直接写概率公式，而是让两个神经网络互搏：\n• [color=#FBBF24][b]判别器 D(x)[/b][/color]：努力给真样本打 1 分、给假样本打 0 分。\n• [color=#38BDF8][b]生成器 G(z)[/b][/color]：把随机噪声 z 映射成假样本，沿着 D(x) 上升的斜率方向挪动，骗过判别器。\n\n[b][color=#34D399]二、纳什均衡与模态坍缩[/color][/b]\n理想终点是假分布与真分布完全重合，判别器彻底分不清真假，曲线压平在 [b]D(x) ≡ 0.5[/b]。切换到「双峰分布」还可直观观察 GAN 经典的[color=#FB7185]模态坍缩[/color]风险（只学其中一座峰）。"
			},
			{
				"id": "lab_10",
				"short": "2.5 残差/U-Net",
				"title": "2.5 深度架构基石 · ResNet 残差、BN/LN 归一化与 U-Net 医学分割",
				"scene": "res://scenes/labs/lab_10_resnet_unet.tscn",
				"guide_title": "本节导览 · ResNet、归一化与 U-Net",
				"guide_summary": "连接医学影像分割与第三幕 Transformer 的三大架构基石：残差直通车、张量归一化与 U-Net 跳跃连接。",
				"guide_detail": "[b][color=#34D399]一、U-Net（医学影像分割基石）[/color][/b]\n编码器下采样抓语义但丢失细节，绿色跳跃连接把浅层高清边缘直传解码器，瞬间找回锯齿边界与 2 像素卫星微病灶（Dice 0.63 → 0.96）。\n\n[b][color=#38BDF8]二、ResNet 残差连接（y = x + F(x)）[/color][/b]\n求导产生的常数「1」开辟无损梯度高速公路，让百层网络不再退化，也是所有 Transformer 层的标准骨架。\n\n[b][color=#FBBF24]三、BatchNorm vs LayerNorm[/color][/b]\n用 3D 张量切片直观对比统计维度，一眼明白为何 3D 小批量医学影像与 Transformer 必须使用 LayerNorm。"
			}
		]
	},
	{
		"name": "第三幕 · 注意力与 Transformer",
		"short": "第三幕",
		"labs": [
			{
				"id": "lab_11",
				"short": "3.1 自注意力",
				"title": "3.1 自注意力机制 · Q/K/V 缩放点积与热力图",
				"scene": "res://scenes/labs/lab_11_attention.tscn",
				"guide_title": "本节导览 · 自注意力机制",
				"guide_summary": "在 O(1) 步内建立任意两词之间的全局联系，并直观验证 1/√d_k 缩放如何防止 Softmax 饱和。",
				"guide_detail": "[b][color=#38BDF8]一、为什么自注意力取代了 RNN？[/color][/b]\nRNN 必须一步步传递隐状态，距离越远梯度越容易消失；自注意力通过 Q·Kᵀ 让任意两个词一步直连，且所有位置完全并行计算。\n\n[b][color=#FBBF24]二、课堂互动演示建议[/color][/b]\n1. 点击「阿莫西林」，看粗亮注意力弧线直接跨越距离连回「青霉素」和「过敏」。\n2. 把 d_k 拉到 128 以上并取消勾选「1/√d_k 缩放」，观察 Softmax 瞬间饱和为 1.00 / 0.00！"
			},
			{
				"id": "lab_12",
				"short": "3.2 Block",
				"title": "3.2 Transformer Block · 多头分工、残差与 Pre-LN / FFN",
				"scene": "res://scenes/labs/lab_12_transformer_block.tscn",
				"guide_title": "本节导览 · Transformer Block",
				"guide_summary": "拆解现代大模型重复堆叠 12~96 层的核心积木：多头议事 (MHA)、独立琢磨 (FFN)、残差与层归一。",
				"guide_detail": "[b][color=#38BDF8]一、四件套分工[/color][/b]\n• [b]Multi-Head Attention[/b]：4 个头分别负责解剖定位、影像征象、临床决策与局部句法，互不干扰再拼接融合。\n• [b]FFN (d→4d→d)[/b]：对每个词独自做非线性知识加工。\n• [b]Pre-LN + Residual[/b]：保证恒等主干畅通无阻，百层模型稳健收敛。"
			},
			{
				"id": "lab_13",
				"short": "3.3 位置RoPE",
				"title": "3.3 位置编码 · 正弦绝对编码与 RoPE 旋转钟表",
				"scene": "res://scenes/labs/lab_13_rope.tscn",
				"guide_title": "本节导览 · 位置编码与 RoPE",
				"guide_summary": "用多频率二维钟表直观证明 RoPE 如何把绝对旋转转化为严格只依赖相对距离 (n-m) 的内积。",
				"guide_detail": "[b][color=#FBBF24]一、课堂王牌演示[/color][/b]\n点击「▶ 自动演示」或拖动「整体平移 Δ」滑块：三个钟表上的金色 Query 指针和青色 Key 指针同步飞转，但[b]两者之间的绿色相对夹角与点积数值纹丝不动[/b]！这正是 Llama / Qwen / DeepSeek 全部采用 RoPE 的数学优雅之处。"
			},
			{
				"id": "lab_14",
				"short": "3.4 预训练",
				"title": "3.4 预训练三大范式 · BERT / GPT / T5 与因果掩码",
				"scene": "res://scenes/labs/lab_14_pretrain_paradigms.tscn",
				"guide_title": "本节导览 · BERT / GPT / T5",
				"guide_summary": "同一套 Transformer 仅靠改动「注意力掩码矩阵 M」，演化出双向理解、自回归生成与编解码三大流派。",
				"guide_detail": "[b][color=#38BDF8]三大流派一眼分清[/color][/b]\n• [color=#38BDF8][b]GPT（Decoder-only）[/b][/color]：下三角因果掩码（上三角 -∞），逐词预测下一 Token，统一当今大语言模型。\n• [color=#34D399][b]BERT（Encoder-only）[/b][/color]：全 0 双向掩码，左右同时汇聚做完形填空，擅长医学抽取与向量检索。\n• [color=#A78BFA][b]T5（Encoder-Decoder）[/b][/color]：编码器双向读源文 + Cross-Attention 喂给因果解码器做摘要与翻译。"
			},
			{
				"id": "lab_15",
				"short": "3.5 高效注意",
				"title": "3.5 长度瓶颈与高效注意力 · FlashAttention、稀疏/SSM 与 GQA/MLA",
				"scene": "res://scenes/labs/lab_15_efficient_attn.tscn",
				"guide_title": "本节导览 · 突破 O(N²) 显存墙",
				"guide_summary": "直击医学超长序列（3D CT、WSI 病理全片）的 O(N²) 显存爆炸，直观对比三大现代破局方案。",
				"guide_detail": "[b][color=#38BDF8]现代大模型突破长度瓶颈的三板斧[/color][/b]\n• [b]FlashAttention[/b]：利用 GPU 片上高速 SRAM 分块 + Online Softmax，数学完全等价却从 O(N²) 显存降至 O(N)。\n• [b]稀疏注意 & Mamba/SSM[/b]：用滑窗 + 病灶全局锚点（O(N·w)）或定长隐状态递归（O(N)）处理超长序列。\n• [b]GQA / MLA[/b]：多头共享或低秩潜向量压缩，将长上下文 KV Cache 压缩 4–16 倍。"
			},
			{
				"id": "lab_16",
				"short": "3.6 MoE专家",
				"title": "3.6 混合专家架构 MoE · 稀疏路由、共享专家与负载均衡",
				"scene": "res://scenes/labs/lab_16_moe.tscn",
				"guide_title": "本节导览 · 混合专家架构 MoE",
				"guide_summary": "把稠密 FFN 升级为「路由器 + 多位专科专家 + 共享专家」，亲眼观察关闭负载均衡时的路由塌缩。",
				"guide_detail": "[b][color=#38BDF8]一、大模型扩容不降速的秘密[/color][/b]\n传统稠密模型扩容 6 倍、算力也涨 6 倍；MoE 让每个 Token 经路由器只激活 Top-2 专科专家，实现「百科全书级总容量 + 小模型级单步算力」。\n\n[b][color=#FB7185]二、课堂必做实验[/color][/b]\n取消勾选「负载均衡损失 L_aux」，立即观察右侧柱状图出现经典[b]路由塌缩[/b]（流量全涌向 E1、其余专家饿死），再重新勾选观察恢复平衡。"
			}
		]
	},
	{
		"name": "第四幕 · 大语言模型与部署",
		"short": "第四幕",
		"labs": [
			{
				"id": "lab_17",
				"short": "4.1 BPE嵌入",
				"title": "4.1 BPE 分词与词向量空间 · 子词压缩与语义几何",
				"scene": "res://scenes/labs/lab_17_bpe_embedding.tscn",
				"guide_title": "本节导览 · BPE 分词与词向量",
				"guide_summary": "亲手推进 BPE 贪心字节对合并，对比罕见医学术语切碎代价，并体验临床词向量的平行算术。",
				"guide_detail": "[b][color=#38BDF8]文本进入大模型的第一道门[/color][/b]\n• [b]BPE 子词切分[/b]：高频医学词根被合并为整体词元，罕见词自动回退为子词组合。\n• [b]词向量语义空间[/b]：肺炎 - 肺部 + 心脏 ≈ 心肌炎，语义关系在几何空间里呈现平行向量平移。"
			},
			{
				"id": "lab_18",
				"short": "4.2 扩展律",
				"title": "4.2 Scaling Laws 与推理扩展 · Chinchilla 配比与慢思考",
				"scene": "res://scenes/labs/lab_18_scaling_laws.tscn",
				"guide_title": "本节导览 · Scaling Laws 与 Test-Time Scaling",
				"guide_summary": "在固定算力下亲手寻找 Chinchilla 最优配比 D≈20N，并体验慢思考思维链如何用推理时间换临床准确率。",
				"guide_detail": "[b][color=#38BDF8]大模型智能涌现的两条扩展曲线[/color][/b]\n• [b]预训练 Scaling[/b]：在 C≈6ND 等算力面上拖动参数 N 与数据 D 配比，定位 U 型损失最低点。\n• [b]推理时 Scaling[/b]：不改模型权重，展开 CoT 思维链与多路径复核投票，显著降低疑难病漏诊率。"
			},
			{
				"id": "lab_19",
				"short": "4.3 LoRA量化",
				"title": "4.3 LoRA 低秩微调与量化部署 · 医学专科高效适配",
				"scene": "res://scenes/labs/lab_19_lora_qlora.tscn",
				"guide_title": "本节导览 · LoRA 与 QLoRA 医院私有化部署",
				"guide_summary": "冻结巨型主干 W_0、仅训极薄低秩旁路 BA，并对比 FP16/INT8/INT4/INT2 量化误差与医院单卡显存。",
				"guide_detail": "[b][color=#34D399]为什么医院本地也能训大模型？[/color][/b]\n• [b]LoRA[/b]：r=8 只需训练 0.39% 参数即可逼近全量微调效果，推理合并后零延迟。\n• [b]QLoRA / INT4[/b]：将 16-bit 权重压至 4-bit NF4 刻度，显存直降 4 倍，让 32B/70B 模型落地医院本地单卡。"
			},
			{
				"id": "lab_20",
				"short": "4.4 对齐GRPO",
				"title": "4.4 SFT、DPO 与 GRPO 对齐 · 临床安全与推理强化",
				"scene": "res://scenes/labs/lab_20_alignment.tscn",
				"guide_title": "本节导览 · SFT、DPO 与 GRPO 对齐",
				"guide_summary": "对比 Pretrain → SFT → DPO 如何严守心梗高危红线，并演示 DeepSeek-R1 零 Critic 的 GRPO 组相对优势。",
				"guide_detail": "[b][color=#34D399]后训练如何塑造「安全又会推理」的临床助手[/color][/b]\n• [b]DPO[/b]：拉高优选安全回答 y_w、压低危险拒选 y_l，并用 β·KL 防止奖励黑客。\n• [b]GRPO[/b]：对同一病例采样一组思维链，用组内均值当基线算相对优势 A_i，省掉庞大 Critic 网络。"
			},
			{
				"id": "lab_21",
				"short": "4.5 解码KV",
				"title": "4.5 自回归解码与 KV Cache · 温度核采样与推理加速",
				"scene": "res://scenes/labs/lab_21_decoding_kvcache.tscn",
				"guide_title": "本节导览 · Temperature/Top-p 与 KV Cache",
				"guide_summary": "实时调节温度与核采样重塑临床下一词概率分布，并对比无缓存 O(T²) 重算 vs KV Cache 增量加速。",
				"guide_detail": "[b][color=#FBBF24]推理端两大核心控制杆[/color][/b]\n• [b]采样解码[/b]：低温 T 保持临床严谨、Top-p 自动截断荒谬长尾词。\n• [b]KV Cache[/b]：Prefill 一次并行填充，Decode 逐词只算最新一行，大幅降低生成延迟。"
			},
			{
				"id": "lab_22",
				"short": "4.6 RAG防幻觉",
				"title": "4.6 RAG 检索增强与临床幻觉抑制 · 混合检索与证据溯源",
				"scene": "res://scenes/labs/lab_22_rag.tscn",
				"guide_title": "本节导览 · 临床 RAG 与混合检索",
				"guide_summary": "在 2D 医学知识库向量空间中对比 Dense / BM25 / Hybrid-RRF 召回，一键开关 RAG 见证幻觉骤降。",
				"guide_detail": "[b][color=#34D399]课堂必做案例：EGFR L858R 靶向药[/color][/b]\n先切换「纯向量 Dense 检索」观察精准基因位点被综述淹没，再切到「Hybrid 混合检索 RRF」瞬间精确召回 [D4] 奥希替尼，并将幻觉风险从 65% 压至 5%！"
			}
		]
	},
	{
		"name": "第五幕 · 多模态与扩散生成",
		"short": "第五幕",
		"labs": [
			{
				"id": "lab_23",
				"short": "5.1 ViT体素",
				"title": "5.1 ViT 图像分块与 3D 医学体素 · 图像如何变成 Token",
				"scene": "res://scenes/labs/lab_23_vit_patch3d.tscn",
				"guide_title": "本节导览 · ViT 与 3D CT 体素分块",
				"guide_summary": "把 2D 胸片与 3D CT 体积切分为 Patch / Tubelet 视觉词元，直观对比分辨率与 O(N²) 算力爆炸。",
				"guide_detail": "[b][color=#38BDF8]打破视觉与语言的架构壁垒[/color][/b]\n• [b]2D Patchify[/b]：Patch 边长减半，Token 数暴涨 4×、注意力算力暴涨 16×。\n• [b]3D Tubelet[/b]：把相邻 Z 层 CT 打包成立体块，完整保留三维病灶立体形态。"
			},
			{
				"id": "lab_24",
				"short": "5.2 MAE/DINO",
				"title": "5.2 视觉自监督：MAE 与 DINOv2 · 无标注预训练医学基座",
				"scene": "res://scenes/labs/lab_24_mae_dino.tscn",
				"guide_title": "本节导览 · MAE 与 DINOv2 自监督",
				"guide_summary": "理解 UNI / Virchow / RETFound 等顶流医学视觉基座如何靠海量无标注影像自学解剖学与病灶定位。",
				"guide_detail": "[b][color=#FBBF24]两大无标注自监督引擎[/color][/b]\n• [b]MAE[/b]：拖动掩码率从 15%（插值作弊）到 75%（被迫学懂解剖结构，且编码器提速 4×）。\n• [b]DINOv2[/b]：局部裁剪对齐 EMA 教师的全局特征，0 张分割标注却自动涌现病灶注意力图！"
			},
			{
				"id": "lab_25",
				"short": "5.3 CLIP对齐",
				"title": "5.3 CLIP / BiomedCLIP 图文对比 · 跨模态对齐与零样本诊断",
				"scene": "res://scenes/labs/lab_25_clip.tscn",
				"guide_title": "本节导览 · CLIP / BiomedCLIP",
				"guide_summary": "利用医院海量「影像+报告」配对做对称 InfoNCE 对比学习，实现零微调的自然语言零样本医学分类。",
				"guide_detail": "[b][color=#38BDF8]用自然语言做通用医学分类器[/color][/b]\n观察 N×N 相似度矩阵的对角线随训练拉亮、图文向量在单位圆上两两重合，再切到「零样本分类」直接用文字提示识别未知影像！"
			},
			{
				"id": "lab_26",
				"short": "5.4 VLM多模态",
				"title": "5.4 多模态大模型 VLM · 视觉投影桥与看图写报告溯源",
				"scene": "res://scenes/labs/lab_26_vlm.tscn",
				"guide_title": "本节导览 · 多模态大模型 VLM",
				"guide_summary": "拆解 ViT → Projector（MLP vs Q-Former 压缩）→ LLM 统一序列，点击报告词反照亮影像对应病灶！",
				"guide_detail": "[b][color=#34D399]课堂互动推荐[/color][/b]\n依次点击右侧生成的放射科报告词语（「毛刺结节」「心影大小」「未见积液」），亲眼看到跨模态注意力光束精准跳向 CT 图像对应的解剖区域！"
			},
			{
				"id": "lab_27",
				"short": "5.5 MedSAM",
				"title": "5.5 MedSAM 提示分割与病理 WSI-MIL · 医学视觉基座落地",
				"scene": "res://scenes/labs/lab_27_medsam_mil.tscn",
				"guide_title": "本节导览 · MedSAM 与全片病理 Attention-MIL",
				"guide_summary": "体验点击正/负提示点与框选实时消除分割歧义，并对比病理 WSI 弱监督注意力定位 vs 均值稀释漏诊。",
				"guide_detail": "[b][color=#34D399]医学视觉基座两大落地范式[/color][/b]\n• [b]MedSAM[/b]：在 CT 图上左键加绿点、右键加红点排除邻近血管，直观消除单点多粒度歧义。\n• [b]WSI Attention-MIL[/b]：仅凭整片级标签，从 36 个组织块中自动把 85%+ 权重锁定在 4 块癌变区！"
			},
			{
				"id": "lab_28",
				"short": "5.6 扩散流匹配",
				"title": "5.6 扩散与流匹配：DDPM / CFG / DiT · 生成模型终章",
				"scene": "res://scenes/labs/lab_28_diffusion_flow.tscn",
				"guide_title": "本节导览 · DDPM、CFG 与 Flow Matching",
				"guide_summary": "拖动扩散时间步 t 与 CFG 引导强度 w 观察从雪花雕刻病灶，并对比 DDPM 弯折采样 vs Flow Matching 直线少步采样。",
				"guide_detail": "[b][color=#38BDF8]生成模型三部曲终章（衔接 2.3 VAE 与 2.4 GAN）[/color][/b]\n• [b]DDPM + CFG[/b]：稳健预测高斯噪声，调节 w 体验清晰控形 vs 过曝伪影。\n• [b]DiT + Flow Matching[/b]：把弯折随机路径拉直为最短速度场，仅 4~8 步直达清晰影像！"
			}
		]
	}
]

const ROADMAP_ACTS: Array = [
	{
		"act": "第一幕 · 启蒙、信息论与无监督",
		"status": "已上线 · 7 个实验室（点击直达）",
		"act_idx": 0,
		"color": Palette.HEX_EMERALD,
		"items": "1.1 拟合  |  1.2 3D 梯度  |  1.3 激活函数全景  |  1.4 空间折叠  |  1.5 反向传播  |  1.6 概率散度  |  1.7 K-Means & PCA"
	},
	{
		"act": "第二幕 · 空间、序列、生成与架构基石",
		"status": "已上线 · 5 个实验室（点击直达）",
		"act_idx": 1,
		"color": Palette.HEX_CYAN,
		"items": "2.1 CNN  |  2.2 RNN/LSTM  |  2.3 VAE  |  2.4 GAN  |  2.5 ResNet · BN/LN · U-Net 医学分割"
	},
	{
		"act": "第三幕 · 注意力与 Transformer",
		"status": "已上线 · 6 个实验室（点击直达）",
		"act_idx": 2,
		"color": Palette.HEX_VIOLET,
		"items": "3.1 自注意力  |  3.2 Block架构  |  3.3 RoPE  |  3.4 预训练范式  |  3.5 Flash/GQA/SSM  |  3.6 MoE 混合专家"
	},
	{
		"act": "第四幕 · 大语言模型与微调部署",
		"status": "已上线 · 6 个实验室（点击直达）",
		"act_idx": 3,
		"color": Palette.HEX_GOLD,
		"items": "4.1 BPE & 词向量  |  4.2 Scaling & 慢思考  |  4.3 LoRA & QLoRA  |  4.4 SFT/DPO/GRPO  |  4.5 解码 & KV Cache  |  4.6 RAG 混合检索"
	},
	{
		"act": "第五幕 · 多模态与扩散生成",
		"status": "已上线 · 6 个实验室（点击直达）",
		"act_idx": 4,
		"color": Palette.HEX_CORAL,
		"items": "5.1 ViT & 3D体素  |  5.2 MAE & DINOv2  |  5.3 CLIP/BiomedCLIP  |  5.4 VLM 投影溯源  |  5.5 MedSAM & WSI-MIL  |  5.6 DDPM / DiT / Flow"
	}
]

const RESOLUTIONS: Array = [
	{"label": "1280 × 720  高清 16:9", "label_en": "1280 × 720  HD 16:9", "size": Vector2i(1280, 720)},
	{"label": "1440 × 810  适中 16:9", "label_en": "1440 × 810  Medium 16:9", "size": Vector2i(1440, 810)},
	{"label": "1600 × 900  宽屏 16:9", "label_en": "1600 × 900  Wide 16:9", "size": Vector2i(1600, 900)},
	{"label": "1920 × 1080  全高清 1080p", "label_en": "1920 × 1080  Full HD 1080p", "size": Vector2i(1920, 1080)},
	{"label": "2560 × 1440  2K 投影", "label_en": "2560 × 1440  2K Projector", "size": Vector2i(2560, 1440)}
]

const EN_ACT_SHORT: Array = ["Act I", "Act II", "Act III", "Act IV", "Act V"]

const EN_LAB_SHORT: Dictionary = {
	"lab_01": "1.1 Fit", "lab_02": "1.2 Grad", "lab_03a": "1.3 Act", "lab_03": "1.4 Fold", "lab_04": "1.5 BP", "lab_05": "1.6 Div", "lab_05b": "1.7 PCA",
	"lab_06": "2.1 CNN", "lab_07": "2.2 RNN", "lab_08": "2.3 VAE", "lab_09": "2.4 GAN", "lab_10": "2.5 UNet",
	"lab_11": "3.1 Attn", "lab_12": "3.2 Block", "lab_13": "3.3 RoPE", "lab_14": "3.4 Pretrain", "lab_15": "3.5 Flash", "lab_16": "3.6 MoE",
	"lab_17": "4.1 BPE", "lab_18": "4.2 Scale", "lab_19": "4.3 LoRA", "lab_20": "4.4 Align", "lab_21": "4.5 KV", "lab_22": "4.6 RAG",
	"lab_23": "5.1 ViT", "lab_24": "5.2 MAE", "lab_25": "5.3 CLIP", "lab_26": "5.4 VLM", "lab_27": "5.5 SAM", "lab_28": "5.6 Diff",
}

const EN_LAB_TITLES: Dictionary = {
	"lab_01": "1.1 Supervised Learning · Least Squares, Generalization & L2 Regularization",
	"lab_02": "1.2 Optimization · 3D Loss Landscape, Learning Rate & SGD / Momentum / Adam",
	"lab_03a": "1.3 Activation Functions Zoo · Curves, Derivatives & 10-Layer Gradient Survival",
	"lab_03": "1.4 Nonlinearity & Space Folding · Why Deep Networks Need Nonlinear Layers",
	"lab_04": "1.5 Backpropagation · Forward Pass, Chain Rule & Weight Updates",
	"lab_05": "1.6 Information Theory · Cross-Entropy, KL / JS Divergence & Wasserstein-1",
	"lab_05b": "1.7 Unsupervised Learning · K-Means Clustering & 2D / 3D PCA Reduction",
	"lab_06": "2.1 Convolutional Neural Networks · Local Receptive Field, Weight Sharing & Pooling",
	"lab_07": "2.2 Sequence Models · RNN Unrolling, Vanishing Gradients & LSTM Cell Highway",
	"lab_08": "2.3 Variational Autoencoders · Latent Continuity, KL Regularization & Reparameterization",
	"lab_09": "2.4 Generative Adversarial Networks · Minimax Game, Nash Equilibrium & Mode Collapse",
	"lab_10": "2.5 Architectural Pillars · ResNet Residuals, BN / LN / IN & Medical U-Net",
	"lab_11": "3.1 Self-Attention · Q/K/V Scaled Dot-Product & Attention Heatmap",
	"lab_12": "3.2 Transformer Block · Multi-Head Specialization, Residuals & Pre-LN / FFN",
	"lab_13": "3.3 Positional Encoding · Sinusoidal PE & RoPE Multi-Frequency Clocks",
	"lab_14": "3.4 Pretraining Paradigms · GPT Causal Mask, BERT MLM & T5 Cross-Attention",
	"lab_15": "3.5 Context Wall & Efficient Attention · FlashAttention, Sparse / SSM & GQA / MLA",
	"lab_16": "3.6 Mixture of Experts (MoE) · Sparse Routing, Shared Expert & Load Balancing",
	"lab_17": "4.1 BPE Tokenization & Embeddings · Subword Merges & Clinical Vector Arithmetic",
	"lab_18": "4.2 Scaling Laws & Test-Time Compute · Chinchilla Ratio & Slow-Thinking CoT",
	"lab_19": "4.3 LoRA & Quantized Deployment · Low-Rank Adapters & QLoRA Hospital VRAM",
	"lab_20": "4.4 Post-Training Alignment · SFT, DPO Safety Margin & GRPO Group Advantage",
	"lab_21": "4.5 Autoregressive Decoding & KV Cache · Temperature / Top-p & Inference Speedup",
	"lab_22": "4.6 RAG & Hallucination Suppression · Hybrid RRF Retrieval & Evidence Grounding",
	"lab_23": "5.1 Vision Transformer (ViT) · 2D Patchify & 3D Volumetric CT Tubelets",
	"lab_24": "5.2 Vision Self-Supervised Pretraining · MAE 75% Masking & DINOv2 Distillation",
	"lab_25": "5.3 CLIP / BiomedCLIP · Image-Text Contrastive Alignment & Zero-Shot Diagnosis",
	"lab_26": "5.4 Vision-Language Models (VLM) · Vision Projector & Report-to-Lesion Grounding",
	"lab_27": "5.5 Medical Vision Foundation · MedSAM Prompt Segmentation & Pathology WSI-MIL",
	"lab_28": "5.6 Diffusion & Flow Matching · DDPM Denoising, CFG Guidance & DiT Straight Flow",
}

const ROADMAP_ACTS_EN: Array = [
	{"act": "Act I · Foundations, Information Theory & Unsupervised", "status": "Live · 7 Labs", "items": "1.1 Fitting  |  1.2 3D Gradient  |  1.3 Activations Zoo  |  1.4 Space Folding  |  1.5 Backprop  |  1.6 Divergence  |  1.7 PCA"},
	{"act": "Act II · Vision, Sequence, Generative & Architecture Pillars", "status": "Live · 5 Labs", "items": "2.1 CNN  |  2.2 RNN / LSTM  |  2.3 VAE  |  2.4 GAN  |  2.5 ResNet · BN/LN · Medical U-Net"},
	{"act": "Act III · Attention & Modern Transformer Architecture", "status": "Live · 6 Labs", "items": "3.1 Self-Attention  |  3.2 Block  |  3.3 RoPE  |  3.4 GPT / BERT / T5  |  3.5 Flash / GQA / SSM  |  3.6 MoE"},
	{"act": "Act IV · Large Language Models, Alignment & Deployment", "status": "Live · 6 Labs", "items": "4.1 BPE & Embeddings  |  4.2 Scaling & CoT  |  4.3 LoRA & QLoRA  |  4.4 SFT / DPO / GRPO  |  4.5 Decoding & KV  |  4.6 RAG"},
	{"act": "Act V · Multimodal Foundation Models & Diffusion", "status": "Live · 6 Labs", "items": "5.1 ViT & 3D CT  |  5.2 MAE & DINOv2  |  5.3 CLIP / BiomedCLIP  |  5.4 VLM  |  5.5 MedSAM & WSI-MIL  |  5.6 DDPM / Flow"},
]

var _brand_label: Label
var _act_opt: OptionButton
var _tab_box: HBoxContainer
var _stage_holder: Control
var _formula_dock: FormulaDock
var _tab_buttons: Array = []
var _subtitle_label: Label
var _lab_guide_badge: HelpBadge
var _hotkey_hint: Label
var _btn_step: Button
var _btn_reset: Button
var _present_btn: Button
var _btn_roadmap: Button
var _btn_lang: Button
var _btn_settings: Button

var _roadmap_overlay: Control
var _settings_overlay: Control
var _lang_overlay: Control
var _lang_zh_card: PanelContainer
var _lang_en_card: PanelContainer
var _lang_startup_chk: CheckButton
var _lang_close_btn: Button
var _res_opt: OptionButton
var _custom_w_spin: SpinBox
var _custom_h_spin: SpinBox
var _fs_chk: CheckButton
var _font_slider: HSlider
var _font_lbl: Label

var _current_act: int = -1
var _current_lab_idx: int = -1
var _current_lab: LabBase = null
var _presentation_mode: bool = false


func _ready() -> void:
	theme = Palette.app_theme
	_restore_saved_window_size()
	_ensure_window_fits_screen()
	_build_ui()
	I18n.language_changed.connect(_on_language_changed)
	_refresh_shell_texts()
	_switch_act(0, 0)
	if I18n.show_picker_on_startup and DisplayServer.get_name() != "headless":
		_show_language_picker(true)


func _restore_saved_window_size() -> void:
	if DisplayServer.get_name() == "headless":
		return
	var cfg := ConfigFile.new()
	if cfg.load(I18n.SETTINGS_PATH) == OK:
		var w := int(cfg.get_value("display", "width", 0))
		var h := int(cfg.get_value("display", "height", 0))
		if w >= 960 and h >= 540:
			DisplayServer.window_set_size(Vector2i(w, h))
			_center_window()


func _save_window_size(sz: Vector2i) -> void:
	var cfg := ConfigFile.new()
	cfg.load(I18n.SETTINGS_PATH)
	cfg.set_value("display", "width", sz.x)
	cfg.set_value("display", "height", sz.y)
	cfg.save(I18n.SETTINGS_PATH)


func _process(_delta: float) -> void:
	if I18n.is_en() and _current_lab != null:
		I18n.localize_tree(_current_lab)


func _ensure_window_fits_screen() -> void:
	var scr_idx := DisplayServer.window_get_current_screen()
	var usable := DisplayServer.screen_get_usable_rect(scr_idx)
	var cur_sz := DisplayServer.window_get_size()
	if usable.size.x > 0 and usable.size.y > 0:
		var target_w := mini(cur_sz.x, usable.size.x - 40)
		var target_h := mini(cur_sz.y, usable.size.y - 60)
		if target_w != cur_sz.x or target_h != cur_sz.y:
			DisplayServer.window_set_size(Vector2i(target_w, target_h))
			_center_window()


func _center_window() -> void:
	var scr_idx := DisplayServer.window_get_current_screen()
	var usable := DisplayServer.screen_get_usable_rect(scr_idx)
	var win_sz := DisplayServer.window_get_size()
	var pos := usable.position + (usable.size - win_sz) / 2
	DisplayServer.window_set_position(Vector2i(maxi(pos.x, usable.position.x), maxi(pos.y, usable.position.y)))


func _build_ui() -> void:
	var bg := ColorRect.new()
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	bg.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var bg_mat := ShaderMaterial.new()
	bg_mat.shader = load("res://shaders/bg_grid.gdshader")
	bg.material = bg_mat
	add_child(bg)

	var root_margin := MarginContainer.new()
	root_margin.set_anchors_preset(Control.PRESET_FULL_RECT)
	root_margin.add_theme_constant_override("margin_left", 10)
	root_margin.add_theme_constant_override("margin_right", 10)
	root_margin.add_theme_constant_override("margin_top", 8)
	root_margin.add_theme_constant_override("margin_bottom", 8)
	add_child(root_margin)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 8)
	root_margin.add_child(vbox)

	# --- Compact Multi-Act Top Bar ---
	var top_panel := PanelContainer.new()
	top_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.062, 0.086, 0.140, 0.94),
		Color(0.20, 0.30, 0.48, 0.85),
		10,
		1
	))
	vbox.add_child(top_panel)

	var top_bar := HBoxContainer.new()
	top_bar.add_theme_constant_override("separation", 6)
	top_panel.add_child(top_bar)

	_brand_label = Label.new()
	_brand_label.text = "AI 原理实验室"
	_brand_label.add_theme_font_override("font", Palette.font_bold)
	_brand_label.add_theme_font_size_override("font_size", 15)
	_brand_label.add_theme_color_override("font_color", Palette.CYAN)
	top_bar.add_child(_brand_label)

	# Compact Act Switcher dropdown
	_act_opt = OptionButton.new()
	_act_opt.focus_mode = Control.FOCUS_NONE
	_act_opt.fit_to_longest_item = false
	_act_opt.clip_text = true
	_act_opt.custom_minimum_size = Vector2(82, 0)
	for i in range(ACTS.size()):
		_act_opt.add_item(str(ACTS[i]["short"]), i)
	_act_opt.item_selected.connect(func(idx: int) -> void: _switch_act(idx, 0))
	top_bar.add_child(_act_opt)

	top_bar.add_child(VSeparator.new())

	_tab_box = HBoxContainer.new()
	_tab_box.add_theme_constant_override("separation", 4)
	top_bar.add_child(_tab_box)

	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	top_bar.add_child(spacer)

	_btn_step = Button.new()
	_btn_step.text = "单步"
	_btn_step.tooltip_text = "快捷键：Space"
	_btn_step.focus_mode = Control.FOCUS_NONE
	_btn_step.pressed.connect(func() -> void:
		if _current_lab != null:
			_current_lab.step_forward()
	)
	top_bar.add_child(_btn_step)

	_btn_reset = Button.new()
	_btn_reset.text = "重置"
	_btn_reset.tooltip_text = "快捷键：R"
	_btn_reset.focus_mode = Control.FOCUS_NONE
	_btn_reset.pressed.connect(func() -> void:
		if _current_lab != null:
			_current_lab.reset_lab()
	)
	top_bar.add_child(_btn_reset)

	_present_btn = Button.new()
	_present_btn.text = "聚焦"
	_present_btn.tooltip_text = "隐藏/显示右侧控制栏（快捷键 P）"
	_present_btn.toggle_mode = true
	_present_btn.focus_mode = Control.FOCUS_NONE
	_present_btn.toggled.connect(_on_presentation_toggled)
	top_bar.add_child(_present_btn)

	_btn_roadmap = Button.new()
	_btn_roadmap.text = "蓝图"
	_btn_roadmap.tooltip_text = "查看五幕课程路线图"
	_btn_roadmap.focus_mode = Control.FOCUS_NONE
	_btn_roadmap.pressed.connect(_toggle_roadmap)
	top_bar.add_child(_btn_roadmap)

	_btn_lang = Button.new()
	_btn_lang.text = "中/EN"
	_btn_lang.tooltip_text = "语言选择 / Language Selection"
	_btn_lang.focus_mode = Control.FOCUS_NONE
	_btn_lang.pressed.connect(func() -> void: _show_language_picker(false))
	top_bar.add_child(_btn_lang)

	_btn_settings = Button.new()
	_btn_settings.text = "设置"
	_btn_settings.tooltip_text = "设置窗口分辨率、全屏与投影字号"
	_btn_settings.focus_mode = Control.FOCUS_NONE
	_btn_settings.pressed.connect(_toggle_settings)
	top_bar.add_child(_btn_settings)

	# --- Subtitle Ribbon ---
	var sub_row := HBoxContainer.new()
	sub_row.add_theme_constant_override("separation", 8)
	vbox.add_child(sub_row)

	_subtitle_label = Label.new()
	_subtitle_label.add_theme_font_override("font", Palette.font_bold)
	_subtitle_label.add_theme_font_size_override("font_size", 14)
	_subtitle_label.add_theme_color_override("font_color", Palette.SKY_LIGHT)
	sub_row.add_child(_subtitle_label)

	_lab_guide_badge = HelpBadge.new("本节导览", "", "")
	sub_row.add_child(_lab_guide_badge)

	var hint_spacer := Control.new()
	hint_spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	sub_row.add_child(hint_spacer)

	_hotkey_hint = Label.new()
	_hotkey_hint.text = "快捷键：1-6 切实验 · [ / ] 切幕 · Space 单步 · R 重置 · P 聚焦 · F11 全屏"
	_hotkey_hint.add_theme_font_size_override("font_size", 12)
	_hotkey_hint.add_theme_color_override("font_color", Palette.TEXT_DIM)
	sub_row.add_child(_hotkey_hint)

	# --- Main Stage Holder ---
	_stage_holder = Control.new()
	_stage_holder.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_stage_holder.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_stage_holder.clip_contents = true
	vbox.add_child(_stage_holder)

	# --- Persistent Formula Dock ---
	_formula_dock = FormulaDock.new()
	vbox.add_child(_formula_dock)

	_build_roadmap_overlay()
	_build_settings_overlay()
	_build_language_overlay()


func _build_roadmap_overlay() -> void:
	if _roadmap_overlay != null:
		remove_child(_roadmap_overlay)
		_roadmap_overlay.queue_free()
	_roadmap_overlay = ColorRect.new()
	_roadmap_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_roadmap_overlay.color = Color(0.02, 0.03, 0.06, 0.78)
	_roadmap_overlay.visible = false
	_roadmap_overlay.gui_input.connect(func(ev: InputEvent) -> void:
		if ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed:
			_roadmap_overlay.visible = false
	)
	add_child(_roadmap_overlay)

	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	center.mouse_filter = Control.MOUSE_FILTER_PASS
	_roadmap_overlay.add_child(center)

	var card := PanelContainer.new()
	card.custom_minimum_size = Vector2(840, 0)
	card.mouse_filter = Control.MOUSE_FILTER_STOP
	card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.068, 0.095, 0.155, 0.98),
		Palette.CYAN,
		14,
		2
	))
	center.add_child(card)

	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 9)
	card.add_child(vb)

	var hdr := HBoxContainer.new()
	vb.add_child(hdr)

	var htitle := Label.new()
	htitle.text = I18n.t("课程全景蓝图 · 从机器学习到多模态医学基础模型", "Curriculum Roadmap · From ML Foundations to Medical Foundation Models")
	htitle.add_theme_font_override("font", Palette.font_bold)
	htitle.add_theme_font_size_override("font_size", 18)
	htitle.add_theme_color_override("font_color", Palette.CYAN)
	htitle.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hdr.add_child(htitle)

	var close_btn := Button.new()
	close_btn.text = I18n.t("关闭", "Close")
	close_btn.pressed.connect(func() -> void: _roadmap_overlay.visible = false)
	hdr.add_child(close_btn)

	for i in range(ROADMAP_ACTS.size()):
		var act_data: Dictionary = ROADMAP_ACTS[i]
		var en_data: Dictionary = ROADMAP_ACTS_EN[i]
		var item_panel := PanelContainer.new()
		var accent := Color(str(act_data["color"]))
		item_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
			Color(0.09, 0.125, 0.20, 0.92),
			Color(accent.r, accent.g, accent.b, 0.55),
			10,
			1
		))
		vb.add_child(item_panel)

		var ivb := VBoxContainer.new()
		ivb.add_theme_constant_override("separation", 3)
		item_panel.add_child(ivb)

		var top_row := HBoxContainer.new()
		ivb.add_child(top_row)

		var act_lbl := Label.new()
		act_lbl.text = str(en_data["act"]) if I18n.is_en() else str(act_data["act"])
		act_lbl.add_theme_font_override("font", Palette.font_bold)
		act_lbl.add_theme_font_size_override("font_size", 15)
		act_lbl.add_theme_color_override("font_color", accent)
		act_lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		top_row.add_child(act_lbl)

		var target_act_idx: int = int(act_data["act_idx"])
		if target_act_idx >= 0:
			var jump_btn := Button.new()
			jump_btn.text = I18n.t("进入此幕 →", "Open Act →")
			jump_btn.focus_mode = Control.FOCUS_NONE
			var aidx := target_act_idx
			jump_btn.pressed.connect(func() -> void:
				_roadmap_overlay.visible = false
				_switch_act(aidx, 0)
			)
			top_row.add_child(jump_btn)
		else:
			var st_lbl := Label.new()
			st_lbl.text = str(en_data["status"]) if I18n.is_en() else str(act_data["status"])
			st_lbl.add_theme_font_size_override("font_size", 12)
			st_lbl.add_theme_color_override("font_color", accent)
			top_row.add_child(st_lbl)

		var desc_lbl := Label.new()
		desc_lbl.text = str(en_data["items"]) if I18n.is_en() else str(act_data["items"])
		desc_lbl.add_theme_font_size_override("font_size", 13)
		desc_lbl.add_theme_color_override("font_color", Palette.TEXT_MAIN)
		ivb.add_child(desc_lbl)


func _build_settings_overlay() -> void:
	if _settings_overlay != null:
		remove_child(_settings_overlay)
		_settings_overlay.queue_free()
	_settings_overlay = ColorRect.new()
	_settings_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_settings_overlay.color = Color(0.02, 0.03, 0.06, 0.72)
	_settings_overlay.visible = false
	_settings_overlay.gui_input.connect(func(ev: InputEvent) -> void:
		if ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed:
			_settings_overlay.visible = false
	)
	add_child(_settings_overlay)

	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	center.mouse_filter = Control.MOUSE_FILTER_PASS
	_settings_overlay.add_child(center)

	var card := PanelContainer.new()
	card.custom_minimum_size = Vector2(460, 0)
	card.mouse_filter = Control.MOUSE_FILTER_STOP
	card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.065, 0.092, 0.152, 0.99),
		Palette.CYAN,
		14,
		2
	))
	center.add_child(card)

	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 12)
	card.add_child(vb)

	var hdr := HBoxContainer.new()
	vb.add_child(hdr)
	var title := Label.new()
	title.text = I18n.t("显示与语言设置", "Display & Language Settings")
	title.add_theme_font_override("font", Palette.font_bold)
	title.add_theme_font_size_override("font_size", 18)
	title.add_theme_color_override("font_color", Palette.CYAN)
	title.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	hdr.add_child(title)
	var close_btn := Button.new()
	close_btn.text = I18n.t("完成", "Done")
	close_btn.pressed.connect(func() -> void: _settings_overlay.visible = false)
	hdr.add_child(close_btn)

	vb.add_child(HSeparator.new())

	# Language quick section inside settings
	var lrow := HBoxContainer.new()
	lrow.add_theme_constant_override("separation", 8)
	vb.add_child(lrow)
	var llbl := Label.new()
	llbl.text = I18n.t("界面语言 / Language", "Language / 界面语言")
	llbl.add_theme_font_override("font", Palette.font_bold)
	llbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	lrow.add_child(llbl)

	var btn_open_lang := Button.new()
	btn_open_lang.text = I18n.t("当前：简体中文 · 切换 →", "Current: English · Switch →")
	btn_open_lang.focus_mode = Control.FOCUS_NONE
	btn_open_lang.pressed.connect(func() -> void:
		_settings_overlay.visible = false
		_show_language_picker(false)
	)
	lrow.add_child(btn_open_lang)

	vb.add_child(HSeparator.new())

	var res_lbl := Label.new()
	res_lbl.text = I18n.t("窗口分辨率", "Window Resolution")
	res_lbl.add_theme_font_override("font", Palette.font_bold)
	vb.add_child(res_lbl)

	_res_opt = Palette.make_option_button()
	for i in range(RESOLUTIONS.size()):
		var lbl_txt := str(RESOLUTIONS[i]["label_en"]) if I18n.is_en() else str(RESOLUTIONS[i]["label"])
		_res_opt.add_item(lbl_txt, i)
	_res_opt.select(0)
	_res_opt.item_selected.connect(_apply_resolution)
	vb.add_child(_res_opt)

	# Custom resolution row (Width x Height + Apply)
	var crow_lbl := Label.new()
	crow_lbl.text = I18n.t("自定义分辨率（宽 × 高）", "Custom Resolution (Width × Height)")
	crow_lbl.add_theme_font_size_override("font_size", 12)
	crow_lbl.add_theme_color_override("font_color", Palette.TEXT_MUTED)
	vb.add_child(crow_lbl)

	var crow := HBoxContainer.new()
	crow.add_theme_constant_override("separation", 6)
	vb.add_child(crow)

	_custom_w_spin = SpinBox.new()
	_custom_w_spin.min_value = 960
	_custom_w_spin.max_value = 7680
	_custom_w_spin.step = 10
	_custom_w_spin.value = 1280
	_custom_w_spin.suffix = " px"
	_custom_w_spin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	crow.add_child(_custom_w_spin)

	var x_lbl := Label.new()
	x_lbl.text = "×"
	x_lbl.add_theme_font_override("font", Palette.font_bold)
	x_lbl.add_theme_color_override("font_color", Palette.TEXT_MUTED)
	crow.add_child(x_lbl)

	_custom_h_spin = SpinBox.new()
	_custom_h_spin.min_value = 540
	_custom_h_spin.max_value = 4320
	_custom_h_spin.step = 10
	_custom_h_spin.value = 720
	_custom_h_spin.suffix = " px"
	_custom_h_spin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	crow.add_child(_custom_h_spin)

	var btn_apply_res := Button.new()
	btn_apply_res.text = I18n.t("应用", "Apply")
	btn_apply_res.focus_mode = Control.FOCUS_NONE
	btn_apply_res.pressed.connect(_apply_custom_resolution)
	crow.add_child(btn_apply_res)

	_fs_chk = CheckButton.new()
	_fs_chk.text = I18n.t("全屏模式", "Fullscreen Mode")
	_fs_chk.focus_mode = Control.FOCUS_NONE
	_fs_chk.toggled.connect(func(v: bool) -> void:
		if v:
			DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_FULLSCREEN)
		else:
			DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_WINDOWED)
			_apply_resolution(_res_opt.selected)
	)
	vb.add_child(_fs_chk)

	var btn_max := Button.new()
	btn_max.text = I18n.t("自适应最大化窗口", "Maximize Window")
	btn_max.focus_mode = Control.FOCUS_NONE
	btn_max.pressed.connect(func() -> void:
		_fs_chk.set_pressed_no_signal(false)
		DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_MAXIMIZED)
	)
	vb.add_child(btn_max)

	vb.add_child(HSeparator.new())

	var frow := HBoxContainer.new()
	vb.add_child(frow)
	var fl := Label.new()
	fl.text = I18n.t("投影仪文字缩放", "Projector Font Scale")
	fl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	frow.add_child(fl)
	_font_lbl = Label.new()
	_font_lbl.text = "%d%%" % int(round(Palette.font_scale * 100.0))
	_font_lbl.add_theme_font_override("font", Palette.font_math)
	_font_lbl.add_theme_color_override("font_color", Palette.GOLD)
	frow.add_child(_font_lbl)

	_font_slider = HSlider.new()
	_font_slider.min_value = 0.85
	_font_slider.max_value = 1.35
	_font_slider.step = 0.05
	_font_slider.value = Palette.font_scale
	_font_slider.value_changed.connect(func(v: float) -> void:
		Palette.set_font_scale(v)
		_font_lbl.text = "%d%%" % int(round(v * 100.0))
	)
	vb.add_child(_font_slider)

	vb.add_child(Palette.make_hint_label(I18n.t(
		"提示：连接教室投影仪时，建议直接按 F11 切换全屏模式。",
		"Tip: Press F11 anytime for classroom projector fullscreen mode."
	)))


func _build_language_overlay() -> void:
	_lang_overlay = ColorRect.new()
	_lang_overlay.set_anchors_preset(Control.PRESET_FULL_RECT)
	_lang_overlay.color = Color(0.02, 0.03, 0.07, 0.86)
	_lang_overlay.visible = false
	_lang_overlay.gui_input.connect(func(ev: InputEvent) -> void:
		if ev is InputEventMouseButton and (ev as InputEventMouseButton).pressed:
			if _lang_close_btn.visible:
				_lang_overlay.visible = false
	)
	add_child(_lang_overlay)

	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	center.mouse_filter = Control.MOUSE_FILTER_PASS
	_lang_overlay.add_child(center)

	var outer := PanelContainer.new()
	outer.custom_minimum_size = Vector2(680, 0)
	outer.mouse_filter = Control.MOUSE_FILTER_STOP
	outer.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.058, 0.084, 0.145, 0.99),
		Palette.CYAN,
		16,
		2
	))
	center.add_child(outer)

	var vb := VBoxContainer.new()
	vb.add_theme_constant_override("separation", 14)
	outer.add_child(vb)

	var top_hdr := HBoxContainer.new()
	vb.add_child(top_hdr)

	var title_box := VBoxContainer.new()
	title_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	title_box.add_theme_constant_override("separation", 3)
	top_hdr.add_child(title_box)

	var t1 := Label.new()
	t1.text = "AI-Lecture-Lab  ·  Choose Language / 语言选择"
	t1.add_theme_font_override("font", Palette.font_bold)
	t1.add_theme_font_size_override("font_size", 20)
	t1.add_theme_color_override("font_color", Palette.CYAN)
	title_box.add_child(t1)

	var t2 := Label.new()
	t2.text = "Switch anytime via the top-bar \"EN/中\" button  ·  随时可点击顶栏一键切换"
	t2.add_theme_font_size_override("font_size", 12)
	t2.add_theme_color_override("font_color", Palette.TEXT_MUTED)
	title_box.add_child(t2)

	_lang_close_btn = Button.new()
	_lang_close_btn.text = "✕"
	_lang_close_btn.focus_mode = Control.FOCUS_NONE
	_lang_close_btn.pressed.connect(func() -> void: _lang_overlay.visible = false)
	top_hdr.add_child(_lang_close_btn)

	vb.add_child(HSeparator.new())

	# Side-by-side Language Cards (English default on left, Simplified Chinese on right)
	var cards_row := HBoxContainer.new()
	cards_row.add_theme_constant_override("separation", 16)
	vb.add_child(cards_row)

	_lang_en_card = _make_lang_card(
		"English (Default)",
		"英文界面",
		"• Full English UI across all 5 Acts & 30 Labs\n• English canvas diagrams, tooltips & guides\n• Standard international math notation",
		"Enter English Lab →",
		Palette.EMERALD,
		"en"
	)
	cards_row.add_child(_lang_en_card)

	_lang_zh_card = _make_lang_card(
		"简体中文",
		"Simplified Chinese",
		"• 完整中文界面与五幕 30 节实验室\n• 医学基础模型临床案例与「?」深度讲解\n• 数学公式保持标准英文符号下标",
		"进入中文实验室 →",
		Palette.CYAN,
		"zh"
	)
	cards_row.add_child(_lang_zh_card)

	vb.add_child(HSeparator.new())

	var foot := HBoxContainer.new()
	vb.add_child(foot)

	_lang_startup_chk = CheckButton.new()
	_lang_startup_chk.text = "每次启动时显示语言选择界面  /  Show language picker on startup"
	_lang_startup_chk.button_pressed = I18n.show_picker_on_startup
	_lang_startup_chk.focus_mode = Control.FOCUS_NONE
	_lang_startup_chk.toggled.connect(func(v: bool) -> void: I18n.set_show_picker_on_startup(v))
	foot.add_child(_lang_startup_chk)


func _make_lang_card(title_str: String, sub_str: String, bullets: String, btn_text: String, accent: Color, code: String) -> PanelContainer:
	var card := PanelContainer.new()
	card.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.085, 0.120, 0.195, 0.96),
		Color(accent.r, accent.g, accent.b, 0.65),
		12,
		2
	))

	var cvb := VBoxContainer.new()
	cvb.add_theme_constant_override("separation", 8)
	card.add_child(cvb)

	var h := Label.new()
	h.text = title_str
	h.add_theme_font_override("font", Palette.font_bold)
	h.add_theme_font_size_override("font_size", 22)
	h.add_theme_color_override("font_color", accent)
	cvb.add_child(h)

	var sub := Label.new()
	sub.text = sub_str
	sub.add_theme_font_size_override("font_size", 12)
	sub.add_theme_color_override("font_color", Palette.TEXT_MUTED)
	cvb.add_child(sub)

	var body := Label.new()
	body.text = bullets
	body.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	body.add_theme_font_size_override("font_size", 13)
	body.add_theme_color_override("font_color", Palette.TEXT_MAIN)
	body.size_flags_vertical = Control.SIZE_EXPAND_FILL
	cvb.add_child(body)

	var btn := Button.new()
	btn.text = btn_text
	btn.focus_mode = Control.FOCUS_NONE
	var c := code
	btn.pressed.connect(func() -> void:
		I18n.set_language(c, true)
		_lang_overlay.visible = false
	)
	cvb.add_child(btn)

	return card


func _show_language_picker(is_startup: bool) -> void:
	_roadmap_overlay.visible = false
	_settings_overlay.visible = false
	_lang_startup_chk.set_pressed_no_signal(I18n.show_picker_on_startup)
	_lang_close_btn.visible = not is_startup
	_refresh_lang_card_highlights()
	_lang_overlay.visible = true
	_lang_overlay.modulate.a = 0.0
	var tw := create_tween()
	tw.tween_property(_lang_overlay, "modulate:a", 1.0, 0.18).set_trans(Tween.TRANS_CUBIC)


func _refresh_lang_card_highlights() -> void:
	if _lang_zh_card == null or _lang_en_card == null:
		return
	var zh_on := I18n.is_zh()
	_lang_zh_card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.10, 0.18, 0.28, 0.98) if zh_on else Color(0.08, 0.11, 0.18, 0.92),
		Palette.CYAN if zh_on else Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.35),
		12,
		2 if zh_on else 1
	))
	_lang_en_card.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.08, 0.22, 0.18, 0.98) if not zh_on else Color(0.08, 0.11, 0.18, 0.92),
		Palette.EMERALD if not zh_on else Color(Palette.EMERALD.r, Palette.EMERALD.g, Palette.EMERALD.b, 0.35),
		12,
		2 if not zh_on else 1
	))


func _on_language_changed(_new_lang: String) -> void:
	_refresh_shell_texts()
	_build_roadmap_overlay()
	_build_settings_overlay()
	_refresh_lang_card_highlights()
	# Keep language overlay on top if open
	if _lang_overlay != null:
		move_child(_lang_overlay, get_child_count() - 1)
	# Reload active act tabs & current lab cleanly so all labels re-initialize in chosen language
	var act_keep := maxi(_current_act, 0)
	var lab_keep := maxi(_current_lab_idx, 0)
	_switch_act(act_keep, lab_keep)


func _refresh_shell_texts() -> void:
	var en := I18n.is_en()
	_brand_label.text = "AI Lab" if en else "AI 原理实验室"
	for i in range(ACTS.size()):
		_act_opt.set_item_text(i, str(EN_ACT_SHORT[i]) if en else str(ACTS[i]["short"]))
	_btn_step.text = "Step" if en else "单步"
	_btn_step.tooltip_text = "Shortcut: Space" if en else "快捷键：Space"
	_btn_reset.text = "Reset" if en else "重置"
	_btn_reset.tooltip_text = "Shortcut: R" if en else "快捷键：R"
	_present_btn.text = "Focus" if en else "聚焦"
	_present_btn.tooltip_text = "Toggle sidebar (Shortcut: P)" if en else "隐藏/显示右侧控制栏（快捷键 P）"
	_btn_roadmap.text = "Map" if en else "蓝图"
	_btn_roadmap.tooltip_text = "View 5-Act Curriculum Roadmap" if en else "查看五幕课程路线图"
	_btn_lang.text = "EN/中" if en else "中/EN"
	_btn_settings.text = "Display" if en else "设置"
	_btn_settings.tooltip_text = "Resolution, Fullscreen & Font Scale" if en else "设置窗口分辨率、全屏与投影字号"
	_hotkey_hint.text = "Keys: 1-7 Lab · [ / ] Act · Space Step · R Reset · P Focus · F11 Fullscreen" if en else "快捷键：1-7 切实验 · [ / ] 切幕 · Space 单步 · R 重置 · P 聚焦 · F11 全屏"
	DisplayServer.window_set_title("AI-Lecture-Lab · Interactive AI Principles Sandbox" if en else "AI-Lecture-Lab · 交互式 AI 原理实验室")


func _apply_resolution(idx: int) -> void:
	if idx < 0 or idx >= RESOLUTIONS.size():
		return
	var target: Vector2i = RESOLUTIONS[idx]["size"]
	_apply_window_dimensions(target)


func _apply_custom_resolution() -> void:
	var w := clampi(int(round(_custom_w_spin.value)), 960, 7680)
	var h := clampi(int(round(_custom_h_spin.value)), 540, 4320)
	_apply_window_dimensions(Vector2i(w, h))


func _apply_window_dimensions(target: Vector2i) -> void:
	_fs_chk.set_pressed_no_signal(false)
	DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_WINDOWED)
	DisplayServer.window_set_size(target)
	if _custom_w_spin != null:
		_custom_w_spin.set_value_no_signal(target.x)
	if _custom_h_spin != null:
		_custom_h_spin.set_value_no_signal(target.y)
	_center_window()
	_save_window_size(target)


func _toggle_roadmap() -> void:
	_settings_overlay.visible = false
	_lang_overlay.visible = false
	_roadmap_overlay.visible = not _roadmap_overlay.visible


func _toggle_settings() -> void:
	_roadmap_overlay.visible = false
	_lang_overlay.visible = false
	var is_fs := DisplayServer.window_get_mode() == DisplayServer.WINDOW_MODE_FULLSCREEN
	_fs_chk.set_pressed_no_signal(is_fs)
	var cur_sz := DisplayServer.window_get_size()
	if cur_sz.x >= 960 and cur_sz.y >= 540:
		_custom_w_spin.set_value_no_signal(cur_sz.x)
		_custom_h_spin.set_value_no_signal(cur_sz.y)
		for i in range(RESOLUTIONS.size()):
			if RESOLUTIONS[i]["size"] == cur_sz:
				_res_opt.select(i)
				break
	_font_slider.set_value_no_signal(Palette.font_scale)
	_font_lbl.text = "%d%%" % int(round(Palette.font_scale * 100.0))
	_settings_overlay.visible = not _settings_overlay.visible


func _on_presentation_toggled(pressed_state: bool) -> void:
	_presentation_mode = pressed_state
	if _current_lab != null:
		_current_lab.set_presentation_mode(_presentation_mode)


func _switch_act(act_idx: int, lab_idx: int = 0) -> void:
	if act_idx < 0 or act_idx >= ACTS.size():
		return
	_current_act = act_idx
	_current_lab_idx = -1
	_act_opt.select(act_idx)

	for ch in _tab_box.get_children():
		_tab_box.remove_child(ch)
		ch.queue_free()
	_tab_buttons.clear()

	var labs: Array = ACTS[act_idx]["labs"]
	for i in range(labs.size()):
		var def: Dictionary = labs[i]
		var lid: String = str(def["id"])
		var btn := Button.new()
		btn.text = str(EN_LAB_SHORT.get(lid, def["short"])) if I18n.is_en() else str(def["short"])
		btn.toggle_mode = true
		btn.focus_mode = Control.FOCUS_NONE
		var lidx := i
		btn.pressed.connect(func() -> void: _switch_lab(lidx))
		_tab_box.add_child(btn)
		_tab_buttons.append(btn)

	_switch_lab(clampi(lab_idx, 0, labs.size() - 1))


func _switch_lab(index: int) -> void:
	if _current_act < 0 or _current_act >= ACTS.size():
		return
	var labs: Array = ACTS[_current_act]["labs"]
	if index < 0 or index >= labs.size() or index == _current_lab_idx:
		return
	_current_lab_idx = index
	HelpSystem.hide_hover()

	for i in range(_tab_buttons.size()):
		var b: Button = _tab_buttons[i]
		b.set_pressed_no_signal(i == index)

	if _current_lab != null:
		_current_lab.queue_free()
		_current_lab = null

	var def: Dictionary = labs[index]
	var lid: String = str(def["id"])
	_subtitle_label.text = str(EN_LAB_TITLES.get(lid, def["title"])) if I18n.is_en() else str(def["title"])
	_lab_guide_badge.help_title = str(def["guide_title"])
	_lab_guide_badge.help_summary = str(def["guide_summary"])
	_lab_guide_badge.help_detail = str(def["guide_detail"])

	var packed: PackedScene = load(str(def["scene"]))
	if packed == null:
		push_error("Failed to load lab scene: " + str(def["scene"]))
		return

	var instance := packed.instantiate()
	_current_lab = instance as LabBase
	_current_lab.set_anchors_preset(Control.PRESET_FULL_RECT)
	_current_lab.formula_updated.connect(_formula_dock.set_formula)
	_current_lab.symbol_highlighted.connect(_formula_dock.highlight_symbol)
	_current_lab.modulate.a = 0.0
	_stage_holder.add_child(_current_lab)
	if I18n.is_en():
		I18n.localize_tree(_current_lab)
	_current_lab.set_presentation_mode(_presentation_mode)

	var tw := create_tween()
	tw.tween_property(_current_lab, "modulate:a", 1.0, 0.20).set_trans(Tween.TRANS_CUBIC).set_ease(Tween.EASE_OUT)


func _unhandled_input(event: InputEvent) -> void:
	if HelpSystem.is_modal_open():
		return
	if event is InputEventKey and event.pressed and not event.echo:
		var ke: InputEventKey = event
		if ke.keycode == KEY_ESCAPE:
			if _roadmap_overlay.visible or _settings_overlay.visible or (_lang_overlay.visible and _lang_close_btn.visible):
				_roadmap_overlay.visible = false
				_settings_overlay.visible = false
				_lang_overlay.visible = false
				get_viewport().set_input_as_handled()
			return
		match ke.keycode:
			KEY_1:
				_switch_lab(0)
			KEY_2:
				_switch_lab(1)
			KEY_3:
				_switch_lab(2)
			KEY_4:
				_switch_lab(3)
			KEY_5:
				_switch_lab(4)
			KEY_6:
				_switch_lab(5)
			KEY_7:
				_switch_lab(6)
			KEY_BRACKETLEFT:
				_switch_act(maxi(0, _current_act - 1), 0)
			KEY_BRACKETRIGHT:
				_switch_act(mini(ACTS.size() - 1, _current_act + 1), 0)
			KEY_SPACE:
				if _current_lab != null:
					_current_lab.step_forward()
					get_viewport().set_input_as_handled()
			KEY_R:
				if _current_lab != null:
					_current_lab.reset_lab()
			KEY_P:
				_present_btn.button_pressed = not _present_btn.button_pressed
			KEY_F11:
				if DisplayServer.window_get_mode() == DisplayServer.WINDOW_MODE_FULLSCREEN:
					DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_WINDOWED)
				else:
					DisplayServer.window_set_mode(DisplayServer.WINDOW_MODE_FULLSCREEN)
			KEY_EQUAL, KEY_KP_ADD:
				Palette.set_font_scale(Palette.font_scale + 0.05)
			KEY_MINUS, KEY_KP_SUBTRACT:
				Palette.set_font_scale(Palette.font_scale - 0.05)
