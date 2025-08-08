# Deep Potential 描述子与势函数构建 Wiki

> 本节给出 **Deep Potential（DP）** 如何从第一性原理数据出发，利用对称性、可扩展性与深度神经网络，构造高保真势能面（PES）的完整技术路线图。

---

## 1 模型需求

| 需求 | 含义 | 数学表达 |
|---|---|---|
| **平移对称性** | 体系整体平移不改变能量 | $E(\{\mathbf r_i\}) = E(\{\mathbf r_i + \mathbf s\})$ |
| **旋转对称性** | 体系整体旋转不改变能量 | $E(\{\mathbf r_i\}) = E(\{U\mathbf r_i\})$ |
| **交换对称性** | 同种原子互换不改变能量 | $E(\dots,\mathbf r_i,\dots,\mathbf r_j,\dots) = E(\dots,\mathbf r_j,\dots,\mathbf r_i,\dots)$ |
| **可扩展性** | 任意增减原子，模型尺寸不变 | $E = \displaystyle\sum_i E_i$ |

---

## 2 能量可扩展性设计

### 2.1 能量分解
$$
E = \sum_{i=1}^N E_i
$$
- 每个原子贡献 **局域能量** $E_i$，仅取决于其 **截断半径 $r_c$** 内的邻居环境 $\mathcal R_i$。  
- 引入截断半径后 **难以考虑长程相互作用**。

### 2.2 局域环境
$$
\mathcal R_i = \{\mathbf r_{ij} \mid r_{ij} < r_c\}, \quad \mathbf r_{ij} = \mathbf r_i - \mathbf r_j
$$
- 使用 **相对坐标** $\mathbf r_{ij}$ 自动满足 **平移对称性**。

---

## 3 描述子（Descriptor）构造

### 3.1 旋转对称性：三角函数嵌入
将笛卡尔坐标转换为 **旋转不变** 的径向-角向特征：
$
\mathbf{R}_i = \Bigl( \underbrace{\frac{1}{r_{i1}},\ \frac{x_{i1}}{r_{i1}^2},\ \frac{y_{i1}}{r_{i1}^2},\ \frac{z_{i1}}{r_{i1}^2}}_{\text{第1邻居}};\ \underbrace{\frac{1}{r_{i2}},\ \frac{x_{i2}}{r_{i2}^2},\ \frac{y_{i2}}{r_{i2}^2},\ \frac{z_{i2}}{r_{i2}^2}}_{\text{第2邻居}};\ \cdots \Bigr)
$

### 3.2 神经网络嵌入
对每条邻居键应用 **共享权重网络** $G_k$：
$
\mathbf{g}_i = \bigl( G_1(r_{i1}),\ G_2(r_{i1}),\ G_3(r_{i1}),\ \dots;\ G_1(r_{i2}),\ G_2(r_{i2}),\ G_3(r_{i2}),\ \dots;\ \cdots \bigr)
$

### 3.3 交换对称性：矩阵乘法
$
(\mathbf{R}_i^\mathsf{T} \mathbf{g}_i)_{1k} = \sum_j G_k(r_{ij})\frac{1}{r_{ij}^2}
$ <br>
$
(\mathbf{R}_i^\mathsf{T} \mathbf{g}_i)_{2k} = \sum_j G_k(r_{ij})\frac{x_{ij}}{r_{ij}^2}
$ <br>
$
(\mathbf{R}_i^\mathsf{T} \mathbf{g}_i)_{3k} = \sum_j G_k(r_{ij})\frac{y_{ij}}{r_{ij}^2}
$ <br>
$
(\mathbf{R}_i^\mathsf{T} \mathbf{g}_i)_{4k} = \sum_j G_k(r_{ij})\frac{z_{ij}}{r_{ij}^2}
$
- 求和形式天然满足 **交换对称性**（邻居顺序无关）。

### 3.4 最终描述子
$
\mathbf{D}_i = (\mathbf{g}_i^\mathsf{T} \mathbf{R}_i)\,(\mathbf{R}_i^\mathsf{T} \mathbf{g}_i)
$
- 维度固定，与邻居数无关 → 保证 **可扩展性**。

---

## 4 势函数与力的解析形式

### 4.1 神经网络映射
$
E_i = \mathcal{N}(\mathbf{D}_i), \qquad E = \sum_i E_i
$
- **$\mathcal N$**：共享权重的 **深度前馈网络（DNN）**，输入为描述子 $\mathbf D_i$，输出为原子能量 $E_i$。

### 4.2 解析力
$
\mathbf{F}_i = -\nabla_{\mathbf{r}_i}E
$
- 网络可微，**自动微分** 直接给出解析力，满足能量-力一致性。

---

## 5 损失函数与训练

| 项 | 表达式 | 权重 | 作用 |
|---|---|---|---|
| 能量误差 | $p_e(E - \hat E)^2$ | $p_e \sim 0.02$ | 全局能量匹配 |
| 力误差 | $p_f\sum_i(\mathbf F_i - \hat{\mathbf F}_i)^2$ | $p_f \sim 1.0$ | 梯度匹配，防止过拟合 |

总损失：
$
\mathcal{L} = p_e(E - \hat{E})^2 + p_f\sum_i\lVert\mathbf{F}_i - \hat{\mathbf{F}}_i\rVert^2
$

---

## 6 精度与 DFT 对比
- **能量散点图**：DP 预测 vs DFT 真值几乎落在 **对角线** 上，  
  典型 RMSE < 3 meV/atom。

---

## 7 典型 DeepMD 训练流程

1. **准备数据**  
   - 收集 DFT 计算的（原子坐标、能量、原子力）。  
2. **模型训练**  
   - 使用 DeePMD-kit：`dp train input.json`  
3. **验证与压缩**  
   - `dp test -m graph.pb` → `dp compress -i graph.pb`  
4. **部署到 MD**  
   - LAMMPS 输入：`pair_style deepmd graph.pb`

---

## 8 小结
| 特性 | 实现方式 |
|---|---|
| 平移对称 | 相对坐标 $\mathbf r_{ij}$ |
| 旋转对称 | 三角函数嵌入 |
| 交换对称 | 求和形式 |
| 可扩展 | $E = \sum_i \mathcal N_i(\mathbf D_i)$ |
| 高精度 | RMSE < 3 meV/atom |