资料来源：

[Deep Potential 方法在材料科学中的综述](https://doi.org/10.1088/2752-5724/ac681d)

[人工智能辅助科学研究（AI for Science）课程](https://www.bohrium.com/courses/2623226705?tab=courses)

---

## 目录
1. 概述  
2. 历史与发展  
3. 核心原理  
4. 开发流程  
5. 性能优化  
6. 应用全景  
7. 软件与资源  
8. 常见问题  
9. 参考文献与外链  

---

## 1 概述
**Deep Potential（DP）** 是一种基于深度学习的原子间势函数，由深度神经网络拟合第一性原理（DFT）产生的能量-力-维里数据集，实现  
> **“DFT 精度 + 经典势速度”**  

| 特性 | 数值/说明 |
|---|---|
| 计算复杂度 | O(N)（线性标度） |
| 精度 | 能量误差 1–3 meV/atom；力误差 30–50 meV/Å |
| 最大规模 | 1 亿原子（Gordon Bell Prize 2020） |
| 开源协议 | LGPL-3.0 |

---

## 2 历史与发展
| 年份 | 里程碑 | 关键文献 |
|---|---|---|
| 2007 | Behler-Parrinello 高维神经网络势 | [PRL 2007](https://doi.org/10.1103/PhysRevLett.98.146401) |
| 2017 | Deep Potential 模型提出 | [arXiv:1707.01478](https://arxiv.org/abs/1707.01478) |
| 2018 | DeePMD-kit v1 开源 | [CPC 2018](https://doi.org/10.1016/j.cpc.2018.03.016) |
| 2020 | 1 亿原子 MD 获 Gordon Bell Prize | [SC20](https://doi.org/10.1109/SC41405.2020.00009) |
| 2023 | DeePMD-kit v3 多后端 | [JCTC 2025](https://doi.org/10.1021/acs.jctc.5c00450) |

---

## 3 核心原理
### 3.1 能量分解
$$
E = \sum_i E_i(\mathcal R_i),\quad \mathbf F_i = -\nabla_{\mathbf r_i}E
$$
- $\mathcal R_i$：原子 $i$ 在截断半径 $r_c$ 内的邻居坐标集合。  
- **线性可扩展**：计算量随原子数线性增长。  

### 3.2 对称性约束
| 对称操作 | 实现方式 |
|---|---|
| 平移 | 使用相对坐标 $\mathbf r_{ij}$ |
| 旋转 | 旋转不变描述符 DeepPot-SE |
| 置换 | 集合/对称函数设计 |

### 3.3 描述符（Descriptor）
| 类型 | 平滑性 | 典型配置 |
|---|---|---|
| **非平滑 DP** | C⁰ 不连续 | 局部坐标系 + 排序 |
| **平滑 DP-SE** | C² 连续 | 径向嵌入 + 角向嵌入 |

---

## 4 开发流程
### 4.1 数据流程图
graph TD
A[DFT 计算<br>VASP/QE/CP2K] -->|能量/力/维里| B(dpdata格式转换)
B --> C[DeePMD-kit 训练]
C --> D{验证误差<br><10 meV/atom?}
D --否--> E[DP-GEN 迭代采样]
E --> A
D --是--> F[压缩/专业化]
F --> G[LAMMPS/GROMACS 模拟]

### 4.2 工具链与命令
| 软件 | 作用 | 安装示例 |
|---|---|---|
| [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit) | 训练/推理 | `conda install -c conda-forge deepmd-kit` |
| [DP-GEN](https://github.com/deepmodeling/dpgen) | 并发学习 | `pip install dpgen` |
| [dpdata](https://github.com/deepmodeling/dpdata) | 格式转换 | `pip install dpdata` |
| LAMMPS | MD 引擎 | 内置 `pair_style deepmd` |

---

## 5 性能优化

### 5.1 DP 压缩
- **思想**：用分段多项式表代替嵌入网络  
- **加速**：CPU 4–18×，GPU 3–16×，内存降 1 阶  
- **命令**  
  ```bash
  dp compress -i graph.pb -o graph-compress.pb -s 0.01

### 5.2 专业化（Specialisation）

#### 背景与动机
- **通用 DP 的局限**：  
  在 DP-GEN 默认采样空间内，对缺陷、表面、相变等“精细物理”覆盖不足，导致  
  - γ-线误差 > 10 %  
  - 位错芯结构偏离 DFT  
  - 相变势垒缺失

#### 实施流程
1. **物理问题拆解**  
   明确需要改进的物理量：  
   | 物理量 | 典型结构 | 误差容忍 |
   |---|---|---|
   | 层错能 γ | γ-线剪切路径 | < 5 mJ/m² |
   | Peierls 势垒 | 位错芯滑移 | < 10 meV |
   | 相变势垒 | 过渡态结构 | < 20 meV |

2. **构造“Special”训练集**  
   - **采样策略**  
     - **剪切变形**：沿 γ-线 0–1 位移，步长 0.05 生成 20 结构  
     - **位错芯**：  
       - 刃/螺位错 3×3×10 超胞，Burgers 矢量沿 <a>  
       - 引入 0–3 % 剪切应变，共 120 结构  
     - **相变路径**：NEB 过渡态 + 随机扰动 50 结构  
   - **加权标记**  
     在原有训练集中插入 `weight = 50–100` 的“Special”数据，保证占比 ≥ 5 %。

3. **重训练与验证**  
   ```bash
   # 1. 准备 Special 数据集
   dpgen autotest -s special.json -p params.json
   # 2. 合并数据并设置权重
   dp train input.json --restart model.ckpt --special special.npy --weight 100
   # 3. 验证
   dp test -m graph.pb -v validation_special/

## 5.3 验证指标与典型案例

### 验证指标
| 物理量 | 误差容忍 |
|---|---|
| γ-线 RMS | < 3 mJ/m² |
| 位错芯能量差 | < 5 meV |
| 相变势垒 | < 15 meV |

### 典型案例
| 体系 | 物理量 | 通用 DP 误差 | 专业化后误差 | 文献 |
|---|---|---|---|---|
| HCP Ti | ⟨a⟩ 位错芯能量差 | 25 meV | 4 meV | Wen et al. 2021[^5] |
| BCC W | Peierls 势垒 | 0.15 eV | 0.04 eV | Wang et al. 2021[^14] |
| 水 | 高压相界 | ΔP ≈ 2 GPa | ΔP ≈ 0.3 GPa | Zhang et al. 2021[^12] |

---

## 5.4 自动化趋势
**Auto-Specialisation**：利用图神经网络自动识别“高误差区域”，无需人工构造结构（预计 2025 发布）。

---

## 6 应用全景
| 类别 | 代表体系 | 模拟规模 | 关键成果 | 公开模型 |
|---|---|---|---|---|
| 单质金属 | Al, Ti, W | 10⁸ 原子 | 弹性常数、缺陷能、熔点 | Al.pb |
| 高熵合金 | CoCrFeMnNi | 10⁷ 原子 | 成分-结构-性能映射 | HEA.pb |
| 电解质 | Li₁₀GeP₂S₁₂ | 10⁴ 原子 | 300–1000 K 扩散系数 | LGPS.pb |
| 水体系 | H₂O | 10⁵ 分子 | 50 GPa 相图 | H2O.pb |
| 二维材料 | MoS₂, In₂Se₃ | 10⁵ 原子 | 摩擦系数、铁电翻转势垒 | MoS2.pb |

---

## 7 软件与资源
| 资源 | 链接 | 说明 |
|---|---|---|
| 官方文档 | [docs.deepmodeling.com](https://docs.deepmodeling.com) | 中英双语教程 |
| DeePMD-kit v3 | [GitHub](https://github.com/deepmodeling/deepmd-kit) | TensorFlow / PyTorch / JAX 多后端 |
| DP-GEN | [GitHub](https://github.com/deepmodeling/dpgen) | Slurm/PBS/LSF/云 HPC 自动调度 |
| DP Library | [dplibrary.deepmd.net](https://dplibrary.deepmd.net) | 一键下载已训练势函数 |
| 中文视频 | [Bilibili](https://space.bilibili.com/1816646518) | 零基础到进阶实操 |

---

## 8 常见问题 FAQ
| 问题 | 回答 |
|---|---|
| 需要多少 DFT 数据？ | 简单体系 1–2 k；合金/缺陷 10–20 k；可迭代补充 |
| 训练时间？ | RTX-4090 单卡约 6–12 h（百万步，8 万结构） |
| GPU 型号要求？ | ≥ 8 GB 显存支持 CUDA 11 以上即可 |
| 如何复现实验？ | 下载 DP Library 对应模型 + 输入脚本即可复现 |

---

## 9 参考文献
[^5]: Wen T Q, Wang R, Zhu L, et al. *npj Comput. Mater.* **7**, 206 (2021).  
[^10]: Wen T Q, Zhang L, Wang H, E W, Srolovitz D J. *Mater. Futures* **1**, 022601 (2022).  
[^12]: Zhang L, Wang H, Car R, E W. *Phys. Rev. Lett.* **126**, 236001 (2021).  
[^14]: Wang X, Wang Y, Zhang L, et al. *arXiv:2111.04281* (2021).

---

> **一句话总结**  
> Deep Potential 通过“数据 + AI”把 DFT 精度扩展到亿原子尺度，已成为材料多尺度模拟的新一代基础设施。