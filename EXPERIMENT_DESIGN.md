# COMP 6704 Individual Assignment — Experiment Design

**Working title (EN):** *Proximal Splitting Algorithms for Sparse Recovery: Convergence, Phase Transitions, and a Restarted FISTA Variant*

**中文题目：** 稀疏恢复中的近端分裂算法：收敛性、相变与重启 FISTA 变体

**Course:** COMP 6704 Advanced Topics in Optimization, PolyU, Fall 2026
**Document date:** 2026-11-28
**Submission deadline:** 2026-11-29 23:59 (Canvas)
**Working directory:** `COMP6704_Individual_Assignment/`
**Status:** Design v1.3 — all experiments complete (E1–E7, incl. §0.5 amendments); report drafted (`report/main.tex`); final state 2026-11-28 late evening

---

## 0.5 Amendments after review（2026-11-28, v1.1）

已在正文中逐处应用；此表供报告撰写时对照：

| # | 修订 | 位置 |
|---|---|---|
| A1 | **条件数定义**：$m<n$ 时 $A^\top A$ 秩亏，Lasso **不**强凸（原 κ=L/μ 无定义）。改为 $\kappa_A=\sigma_{\max}(A)/\sigma_{\min}(A)$（A 满行秩），有效问题条件数 $L/\mu_{\rm RSC}\in[1,\kappa_A^2]$，$\mu_{\rm RSC}=\sigma_{\min}(A_S)^2\ge\sigma_{\min}(A)^2$。restart/线性收敛表述改为局部强凸/quadratic growth | §4.5、E5c、H4 |
| A2 | E5a 噪声：$\sigma=0$ 时 $\lambda=\alpha\sigma\sqrt{2\log n}$ 退化 → $\sigma=0$ 单独用 $\lambda=10^{-4}\lambda_{\max}$；OMP 加入 E5a（停止 $\|r\|_2\le\sigma\sqrt m$），与 H3 对应 | E5a、H3 |
| A3 | SAR-FISTA 的 BB 曲率必须用**同序列点差**：$s=y_k-y_{k-1}$，$z=g_k-g_{k-1}$（都在外推点），不能混用 $x$ 差与 $y$ 梯度 | §4.3.1、App. D |
| B1 | E3 增加**高预算收敛参考**（FISTA 20k iter）作为 Lasso 估计器本身的相变边界（H2 的直接证据）；seeds 5→10（实测 E3 为分钟级，远低于 30 min 预算） | E3 |
| B2 | 增加**对偶证书**：$u=r\min(1,\lambda/\|A^\top r\|_\infty)$ 对偶可行，gap $=F+\tfrac12\|u\|^2-\langle u,y\rangle\ge0$ 且在最优处 tight。ISTA/FISTA 零额外成本（$A^\top r$ 即梯度项）。主停止准则仍为 KKT | §3.3、§3.5、E2 |
| B3 | E4 增加 **Shepp-Logan phantom**（skimage 自带，零下载）作 partial-DCT CS 的经典 demo 面板 | E4、§5.2 |
| B4 | Olivetti **按 subject 划分**（数据按 40 人×10 张排序）：subject 0–1 → val 20 张，2–11 → test 100 张，避免同一人脸泄漏 | §5.2 |
| B5 | E4 的 λ **按 (sensing, basis, δ) 组合**分别调（组合内 solver 共享），避免全局 λ 失配污染 H6 | E4 |
| C1 | tracemalloc 不追踪 numpy 数据缓冲区 → E6 内存改用 psutil RSS（已装 psutil 5.9.0） | E6、App. D |
| C2 | 本机 numpy 为 MKL（mkl-sdl 2023.1）→ 线程实验必须设 `MKL_NUM_THREADS` | §5.4、E6 |
| C3 | support/F1/churn/success 统一用阈值化 support $\lvert x_j\rvert>10^{-8}\max(\|x\|_\infty,\epsilon)$（小 λ 下 soft-thresholding 残留 ~$10^{-20}$ 系数） | §3.5、App. D |
| C4 | CSV 增加 `stop_reason` 列；ADMM/PDHG 的 KKT 每 10 iter 查一次（省 rmatvec） | §5.4 |

### v1.2–v1.3 amendments（实现阶段，2026-11-28 晚）

| # | 修订 | 位置 |
|---|---|---|
| D1 | **E3 成功判据修正**：原 `support F1 == 1` 在有限 λ 下不可达（Lasso 保留幅值 ~10⁻⁴ 的伪支撑项，实测 ρ≥0.15 时 F1≈0.86–0.99）；改用标准判据 E_rel≤10⁻³（+凸方法 KKT≤10⁻⁴）。OMP 只用 E_rel（其 LS 解在支撑上梯度为 0，归一化 KKT 恒为 1，判据不适用）。support F1 作次级分析 | E3 |
| D2 | **SAR history 混 λ 伪影**：continuation 早期阶段在更大 λ 下求解，target-λ 目标值先升后降；history 现按 target λ 记录并带 stage 标记，收敛曲线只画最终阶段 | E2、fig2 |
| D3 | **debias 保护**：\|S\|>0.9m 时最小范数解过拟合（实测 PSNR 18.7→8.2 dB 崩溃）→ 跳过并记录 `skipped_large_support`；图像上 debias 整体中性偏负（23.75→23.53 dB），H5 图像部分被证伪，如实报告 | §4.3.3、E7 |
| D4 | **E4 预算调整**（实测稠密 gemv 内存带宽 38GB/s、线程无效，原配置需 13h+）：固定预算 300 iter（λ 选择同预算）、测试人脸 60 张、CD 20 张、natural s2（128² 稠密高斯）只跑 δ=0.25（δ 曲线由 s3 partial-DCT 补全）、natural λ 网格 4 值 | §6 E4 |
| D5 | **E5c record_every 修正**：原 `record_every=mi+1` 使求解器只在最后一步查 KKT（iter-to-KKT 数据作废）；改为每 100 iter 检查，慢方法预算加大（ISTA 500k、PDHG 100k、ADMM 50k） | E5c |
| D6 | **E5b λ 网格扩展**：加 0.3λ_max 使 U 曲线右侧完整（5% 噪声下最优 λ≈0.1λ_max） | E5b |
| D7 | **E4 断点续跑**：`--resume` 按 (experiment, sensing, δ, size, mask, img, solver) 键跳过已完成行；natural/shepp 用独立 experiment 标签避免键碰撞 | §11 |
| D8 | **SAR 总迭代预算收紧**：最后阶段预算 = max_iter − 已用，总迭代不超过 max_iter（原实现有 +max_iter/J 的溢出） | §4.3 |
| D9 | **实测发现（写入报告）**：E3 全网格未收敛比例 ISTA 99.6%/ADMM 99.8%/PDHG 95.2%（2000 iter 预算），interior cell (δ=0.5,ρ=0.2) 估计器 100% 成功而慢方法报 0%；E5c κ=10→10⁴ 迭代增长 ISTA ×19/FISTA ×16/SAR ×20/FISTA-R ×5.9（restart 是条件数鲁棒性来源）；E7 消融 restart −52%、BB 再 −33%、continuation +58%（无噪声区负收益，H4 部分证伪）；E5a OMP 低噪优（0.066 vs 0.113）高噪崩（0.916 vs 0.749，H3 证实）；E6 MKL 线程加速仅 1.2–1.7×（带宽瓶颈） | Results |

---

## 0. Executive summary（决策摘要）

### 0.1 选定的实验

在**稀疏恢复 / 压缩感知（compressed sensing）**这一经典凸优化问题上，统一比较 7 类求解算法，并提出一个**带安全保护的、自适应重启的 FISTA 变体（SAR-FISTA）**：

\[
\hat x(\lambda)\in \arg\min_{x\in\mathbb R^n}\;
F_\lambda(x)=\frac12\|Ax-y\|_2^2+\lambda\|x\|_1,
\qquad y=Ax^\star+\varepsilon .
\]

- **问题类型**：凸、非光滑、可能病态；是课程中“凸优化 + 无约束/复合优化”的直接实例。
- **算法族**： proximal gradient（ISTA/FISTA/restart）、operator splitting（ADMM）、primal–dual（PDHG）、coordinate descent（CD）、greedy（OMP），以及本文的 **SAR-FISTA**。
- **数据**：合成稀疏向量（可控 sparsity、measurement rate、condition number、noise）+ 公共数据集 **Olivetti Faces**（400 张 64×64 灰度人脸，经 scikit-learn 获取）+ **scikit-image** 自带公共自然图像（camera/astronaut/brick/grass，128×128 patch）。全部可在本机离线/秒级获取。
- **实验规模**：相变图、收敛曲线、真实图像重建、噪声/λ/条件数稳定性、计算复杂度 scaling、组件消融，共 7 组实验。
- **硬件**：本机 AMD Ryzen 9 8940HX（16C/32T）+ 32 GB RAM；纯 NumPy/SciPy CPU 实现即可，预计全部实验 3–4 小时跑完（含调试余量）；不需要 GPU、不需要新装依赖。

### 0.2 与 Group 1 的区别（硬性要求）

课程明确要求 individual topic **必须不同于 group project**。Group 1 做的是：

> “Optimizers Under a Common Protocol: Convergence, Stability, Conditioning and Mechanism Ablations” — 在 MNIST CNN 与 tiny Transformer 上比较 14 种**深度网络优化器**（SGD/Momentum/Adam/AdamW/Lion/Muon/Shampoo/Sophia/LAMB/…）。

本设计与其在**问题、算法、数据、指标**四个维度均不重叠：

| 维度 | Group 1 | 本 Individual Assignment |
|---|---|---|
| 问题 | 非凸经验风险最小化（神经网络训练） | 凸、非光滑稀疏恢复（Lasso/BPDN） |
| 变量 | 神经网络参数张量 | 稀疏系数向量 $x\in\mathbb R^n$ |
| 目标 | 训练损失 / 测试精度 | $F_\lambda$、KKT 残差、$\ell_2$ 恢复误差、PSNR/SSIM |
| 算法 | SGD、Adam、Muon、Shampoo 等 | ISTA、FISTA、ADMM、PDHG、CD、OMP、SAR-FISTA |
| 数据 | MNIST、字符级 Transformer | 合成稀疏信号、Olivetti 人脸、自然图像 |
| 理论 | 优化器机制、条件数、seed 稳定性 | proximal 算子、对偶/KKT、RIP、相变、收敛率 |
| 结论类型 | 哪个 optimizer 在何种训练任务更好 | 哪类 splitting/greedy 算法在何种采样/噪声/尺度下更好 |

只复用 Group 1 的**实验纪律**（统一 seed、统一调参预算、收敛曲线、稳定性分析），不复用任何题目内容、算法实现、数据或结果。这一点会在报告 Introduction 的 “Scope and relation to the group project” 段落中明确写出。

### 0.3 预期贡献

1. **统一基准**：在同一测量算子、同一 $\lambda$、同一停止准则、同一调参预算下比较 7 类算法，区分“统计解的质量差异”与“计算效率差异”。
2. **SAR-FISTA**：将 safeguarded Barzilai–Borwein（BB）步长、梯度/函数值自适应重启、$\lambda$-continuation 组合为一个实用加速器，并用消融实验量化每个组件。
3. **相变与稳定性分析**：用 $(m/n,k/m)$ 相变图比较凸算法与 OMP；用噪声、$\lambda$、条件数三个维度分析稳定性与失效模式。
4. **真实图像实验**：在 Olivetti 与自然图像上验证 wavelet/DCT 稀疏基、Gaussian/partial-DCT 测量矩阵的交互，报告 PSNR/SSIM 与运行时间。
5. **支持集稳定性分析**（较有新意）：追踪迭代过程中 estimated support 的 churn，分析其与收敛速度、debiasing 收益的关系。

### 0.4 可行性结论

已在本机做过 smoke test（详见 Appendix C）：

- Olivetti Faces 下载 2.8 s；DCT 128×128 变换约 0.08 ms；$512\times1024$ dense matvec 约 0.071 ms；BLAS 实测约 175 GFLOPS。
- FISTA 在 $n=256,m=128$ 上跑 500 iter 约 23 ms；ADMM 约 35 ms。全部实验可在 CPU 上完成。
- 纯 NumPy/SciPy/scikit-learn/scikit-image/PyWavelets 已安装；无需 GPU、无需网络（除首次下载 Olivetti）。
- 主要风险不是算力，而是**24 小时内的实现 + 写作时间**；因此实验按优先级分层（见 §10）。

---

## 1. Assignment constraints and positioning

### 1.1 作业要求拆解

| 要求 | 本设计的应对 |
|---|---|
| Topic 与 group 不同 | 见 §0.2；凸稀疏恢复 vs 非凸网络训练 |
| Motivation + literature review | §2 + §13 的 30 余篇核心文献；报告 Related Work 按“CS 理论 / proximal 算法 / 加速与重启 / 基准与复现”组织 |
| Formal problem formulation | §3：测量模型、Lasso/BPDN、KKT、对偶、RIP、相变 |
| Solution methods（含自己设计） | §4：7 类 baseline + SAR-FISTA；复杂度表 + 收敛性表 |
| 算法有效性/无效性 | §6 的 E1–E7 均包含失败模式与边界条件；报告 Discussion 专门讨论 |
| 大规模真实数据（加分项） | Olivetti 400 张 + 自然图像 128×128；规模不算“超大规模”，但足以做统计；报告诚实说明 |
| 最多 10 页，NeurIPS 2025 | §12 的页数预算 + Overleaf 模板（本机无 LaTeX，见 §11.4） |
| Code reproducibility 10% | §11：README、pinned requirements、one-command、unit tests、CSV 日志 |
| 提交命名/大小/Canvas | §10.4 + Appendix E checklist |

### 1.2 与课程概念的联系

本实验会显式使用并在报告中标注以下课堂概念：

- **凸集/凸函数**：$F_\lambda$ 的凸性；$\ell_1$ 范数的非光滑性。
- **subgradient / 次微分**：$\partial\|x\|_1$ 与 KKT 条件。
- **proximal operator**：soft-thresholding $S_\tau$。
- **L-smoothness 与强凸性**：$L=\|A\|_2^2$；$m\ge n$ 时 $A^\top A$ 的最小特征值给出 $\mu$。
- **梯度下降 / momentum / Nesterov 加速**：ISTA → FISTA。
- **对偶与 KKT**：Lasso 的对偶可行性条件 $\|A^\top(y-Ax)\|_\infty\le\lambda$。
- **operator splitting**：ADMM、PDHG。
- **coordinate descent / greedy**：CD、OMP。
- **收敛率**：$O(1/k)$、$O(1/k^2)$、线性收敛、条件数依赖。
- **RIP / 相变**：压缩感知的可恢复性理论。

### 1.3 研究问题（RQ）

- **RQ1（质量与速度）**：在同一 Lasso 实例上，first-order、splitting、coordinate、greedy 方法的解质量、收敛率、time-to-tolerance 如何不同？
- **RQ2（相变与稳定性）**：它们的经验相变边界在 $(m/n,k/m)$ 平面上差多少？在噪声、$\lambda$、条件数变化下谁更稳定、谁先失效？
- **RQ3（提出的方法）**：SAR-FISTA 是否比 FISTA/FISTA-restart/ADMM/PDHG 更快达到高精度？增益来自 BB、restart、continuation、debiasing 中的哪一个？
- **RQ4（结构选择）**：稀疏基（DCT vs wavelet）与测量矩阵（Gaussian vs partial-DCT）的交互如何影响真实图像恢复？理论上的 incoherence 能否解释实验现象？

### 1.4 候选选题比较（为什么选这个）

| 候选 | 优点 | 风险/不足 | 结论 |
|---|---|---|---|
| **稀疏恢复 / compressed sensing**（本设计） | 凸但非光滑，理论深（RIP/相变/KKT）；算法族多样；公共数据易得；可视化强；与 Group 1 完全不重叠 | 真实图像 PSNR 不会很高（固定基）；需要实现 7 个 solver | **选用** |
| TV 图像去噪/重建 | 视觉好；ADMM/PDHG 很自然 | 与 CS 部分重叠；相变/恢复理论较弱；数据实验占主导 | 备选（可作 future work） |
| 投资组合优化（convex QP） | 约束优化、风险-收益可视化好 | 公共股票数据依赖 API/网络；算法多样性较低；与课程“信号处理”线较远 | 不选 |
| 云资源分配 / LP | 线性规划是课程核心；数据可合成 | LP 太“顺滑”，算法深度和 non-smooth 分析较少；公共数据不标准 | 不选 |
| Bayesian hyperparameter optimization | 与 ML 结合紧密；有公共数据集 | 与 Group 1 的 ML 训练主题过近；需要大量短训练，CPU 时间不可控；不是凸/近端主线 | 不选 |

---

## 2. Motivation

### 2.1 应用背景

从欠定线性测量中恢复稀疏信号是许多成像与信号处理系统的核心：

- **MRI**：减少 k-space 采样以缩短扫描时间（Lustig et al., 2007）。
- **计算成像/显微/雷达**：测量成本高，稀疏先验可显著减少采样。
- **人脸/图像恢复**：固定基（DCT/wavelet）下自然图像近似稀疏。
- **传感器网络**：压缩测量降低传输与存储。

### 2.2 为什么这是一个“优化”问题

测量数 $m<n$，直接解 $Ax=y$ 是欠定的；加入 $\ell_1$ 先验后得到凸但非光滑的复合优化问题。它同时具备：

- **理论深度**：RIP/coherence 给出精确恢复条件；Lasso 的 KKT 与对偶给出可验证的最优性证书；相变刻画样本复杂度。
- **算法多样性**：proximal gradient、ADMM、PDHG、CD、OMP 代表五类完全不同的思路，适合做“同一问题、不同算法”的比较。
- **可视化强**：收敛曲线、相变热图、图像重建面板、support churn 都很直观。
- **本机可完成**：$n\le 16{,}384$、$m\le 4{,}096$ 的 CPU 实验即可支撑 10 页报告。

### 2.3 与 Group 1 的“优化器比较”相比，本研究的新意在哪里

Group 1 比较的是**同一类一阶随机优化器**在非凸训练中的表现；本实验比较的是**不同数学结构**的算法（proximal / splitting / dual / coordinate / greedy）在**有最优性证书的凸问题**上的表现。因此可以回答 Group 1 无法回答的问题：

- 当存在全局最优和 KKT 证书时，算法排名是否仍然依赖任务？
- 加速方法的理论 $O(1/k^2)$ 在真实精度区间是否出现？
- greedy 方法在无噪声低稀疏时是否“打败”凸方法？在噪声/相干性下何时崩溃？
- 条件数 $\kappa$ 如何改变 restart/BB 的收益？

---

## 3. Problem formulation

### 3.1 Measurement model

令 $x^\star\in\mathbb R^n$ 为稀疏（或可压缩）系数向量，$A\in\mathbb R^{m\times n}$ 为已知测量矩阵，$m<n$：

\[
y = A x^\star + \varepsilon,\qquad \varepsilon\sim\mathcal N(0,\sigma^2 I_m).
\]

图像情形下，$u\in\mathbb R^N$ 为图像，$\Psi\in\mathbb R^{N\times N}$ 为 orthonormal 稀疏基（2D DCT 或 orthogonal wavelet），$x=\Psi u$ 为系数：

\[
u=\Psi^\top x,\qquad y=\Phi u+\varepsilon=\underbrace{\Phi\Psi^\top}_{A}x+\varepsilon .
\]

- $\Phi\in\mathbb R^{m\times N}$：Gaussian 随机测量，或 variable-density partial-DCT 测量。
- $\Psi$：orthonormal，因此 $\Psi^{-1}=\Psi^\top$；实现中用 `scipy.fft.dctn/idctn` 或 `pywt.wavedec2/waverec2`。
- 关键：**测量基与稀疏基不能相同**。若 $\Phi$ 直接是 DCT 系数掩码且 $\Psi$ 也是 DCT，则 $A$ 就是掩码，问题退化为“已知部分系数、置零其余”，不是压缩感知（本机 smoke test 中该错误设置只有约 5 dB PSNR）。本设计统一使用 $A=\Phi\Psi^\top$。

### 3.2 Estimator: Lasso / BPDN

\[
\boxed{\;\hat x(\lambda)\in\arg\min_{x\in\mathbb R^n}\;
F_\lambda(x)=\frac12\|Ax-y\|_2^2+\lambda\|x\|_1\;}
\]

- $\lambda\ge0$ 是正则化参数；$\lambda$ 越大越稀疏。
- $\lambda_{\max}=\|A^\top y\|_\infty$ 时 $x=0$ 最优；实验中用 $\lambda=\rho\,\lambda_{\max}$ 参数化，$\rho\in(0,1]$，使不同 $A,y$ 之间可比。
- 无噪声时，$\lambda\to0$ 的极限对应 Basis Pursuit（BP）：$\min\|x\|_1$ s.t. $Ax=y$。
- 图像情形：$x$ 是 wavelet/DCT 系数；$\hat u=\Psi^\top\hat x$。

### 3.3 Optimality conditions and certificates

令残差 $r=y-A\hat x$，$a_j$ 为 $A$ 的第 $j$ 列。KKT 条件为

\[
A^\top r\in\lambda\,\partial\|\hat x\|_1,
\]

即

\[
\begin{cases}
|a_j^\top r|\le\lambda, & \hat x_j=0,\\[2pt]
a_j^\top r=\lambda\,\mathrm{sign}(\hat x_j), & \hat x_j\ne0.
\end{cases}
\]

定义归一化 KKT 残差（用于停止准则和最优性证书）：

\[
\mathrm{KKT}(x)=\frac{1}{\lambda}\max\Bigl\{
\max_{j:\hat x_j=0}\bigl(|a_j^\top r|-\lambda\bigr)_+,\;
\max_{j:\hat x_j\ne0}\bigl|a_j^\top r-\lambda\,\mathrm{sign}(\hat x_j)\bigr|
\Bigr\}.
\]

- 凸问题下 $\mathrm{KKT}(x)=0$ 等价于全局最优。
- 报告同时使用“相对目标值 gap” $ (F_\lambda(x)-F_\lambda^\star)/\max(1,|F_\lambda^\star|)$，其中 $F_\lambda^\star$ 由最长运行/参考求解器给出。
- 对偶：$\max_{z}\;-\frac12\|z\|_2^2+z^\top y$ s.t. $\|A^\top z\|_\infty\le\lambda$；可用投影后的对偶可行点给出下界，但本实验以 KKT 为主，避免实现复杂度。

### 3.4 Recovery theory（报告 Related Work/Formulation 的理论支撑）

- **RIP**：若 $A$ 满足 $k$ 阶 RIP，$\delta_{2k}<\sqrt2-1$，则 BP 精确恢复任意 $k$-稀疏 $x^\star$（Candès–Tao, 2005；Candès–Romberg–Tao, 2006）。
- **Gaussian 测量**：$m\ge Ck\log(n/k)$ 时 RIP 以高概率成立；这是相变图的理论背景（Donoho–Tanner, 2005/2009）。
- **Coherence**：$\mu(A)=\max_{i\ne j}|a_i^\top a_j|/(\|a_i\|_2\|a_j\|_2)$；$k<\frac12(1+1/\mu)$ 时 BP/OMP 可恢复。Wavelet–Fourier/DCT 的 incoherence 比 Gaussian 差，但 structured sampling 更实用。
- **噪声稳定性**：$\lambda\gtrsim2\|A^\top\varepsilon\|_\infty$ 时，Lasso 的误差被 $O(\sigma\sqrt{k\log n})$ 控制（Bickel–Ritov–Tsybakov, 2009；Negahban et al., 2012）。
- **可压缩图像**：自然图像系数不是严格稀疏，而是按幅值衰减；恢复误差由“最佳 $k$ 项逼近误差 + 噪声”控制。这解释了真实图像 PSNR 不会像合成实验那样接近无穷大。
- **相变**：固定 $n$，在 $(\delta=m/n,\rho=k/m)$ 网格上估计成功概率，比较不同算法的经验边界。

### 3.5 Metrics

| 指标 | 定义/说明 | 用于 |
|---|---|---|
| Relative recovery error | $E_{\rm rel}=\|\hat x-x^\star\|_2/\|x^\star\|_2$ | 合成实验 |
| Support precision/recall/F1 | $\hat S=\{j:\hat x_j\ne0\}$ vs $S^\star$ | 合成实验 |
| Exact support recovery | $\hat S=S^\star$（0/1） | 相变 |
| Objective | $F_\lambda(\hat x)$ | 全部 |
| KKT residual | 上式；归一化 | 全部 |
| Dual gap | $F(x)+\frac12\|u\|_2^2-\langle u,y\rangle$，$u=r\min(1,\lambda/\|A^\top r\|_\infty)$ 对偶可行，gap≥0 且在最优处 tight | 全部（certificate） |
| Iterations/time to tolerance | 达到 $E_{\rm rel}\le10^{-3}$ 或 KKT $\le10^{-4}$ 所需 iter/秒 | E2/E7 |
| PSNR | $10\log_{10}(1/\mathrm{MSE})$，图像归一到 $[0,1]$ | 图像 |
| SSIM | scikit-image `structural_similarity`，`data_range=1` | 图像 |
| Support churn | $\lvert S_k\triangle S_{k-1}\rvert/\max(\lvert S_k\rvert,1)$ | E7 |
| Empirical rate | $\log(F-F^\star)$ vs $\log k$ 的斜率；线性阶段用 $\log(F-F^\star)$ vs $k$ 的斜率 | E2 |
| Runtime/memory | `perf_counter` / `tracemalloc` 峰值 | E6 |

---

## 4. Algorithms

### 4.1 Unified composite template

所有 first-order/splitting 方法都针对

\[
\min_x\; f(x)+g(x),\qquad f(x)=\frac12\|Ax-y\|_2^2,\quad g(x)=\lambda\|x\|_1
\]

其中 $\nabla f(x)=A^\top(Ax-y)$ 是 $L$-Lipschitz，$L=\|A\|_2^2$；$g$ 的 proximal operator 是 soft-threshold：

\[
\operatorname{prox}_{\tau g}(v)=S_{\tau\lambda}(v)=\mathrm{sign}(v)\odot\max(|v|-\tau\lambda,0).
\]

### 4.2 Baselines（7 类，覆盖不同数学结构）

| 方法 | 类别 | 更新（核心） | 每 iter 主要成本 | 需要调参 |
|---|---|---|---|---|
| **ISTA** | proximal gradient | $x^{k+1}=S_{\lambda/L}(x^k-\frac1L A^\top(Ax^k-y))$ | 1 matvec + 1 rmatvec | 步长 $1/L$ |
| **FISTA** | accelerated proximal gradient | $y^k=x^k+\frac{t_{k-1}-1}{t_k}(x^k-x^{k-1})$；$x^{k+1}=S_{\lambda/L}(y^k-\frac1L A^\top(Ay^k-y))$；$t_{k+1}=\frac{1+\sqrt{1+4t_k^2}}2$ | 1 matvec + 1 rmatvec | 步长 $1/L$ |
| **FISTA-R** | FISTA + adaptive restart | 当 $\langle y^k-x^{k+1},x^{k+1}-x^k\rangle>0$ 时 reset $t=1$ 并从 $x^k$ 重算 | 同 FISTA | 重启准则 |
| **ADMM** | operator splitting | $x^{k+1}=(A^\top A+\rho I)^{-1}(A^\top y+\rho(z^k-u^k))$；$z^{k+1}=S_{\lambda/\rho}(x^{k+1}+u^k)$；$u^{k+1}=u^k+x^{k+1}-z^{k+1}$ | 缓存 Cholesky 后 1 matvec + $O(n^2)$ | $\rho$ |
| **PDHG** | primal–dual | $z^{k+1}=\frac{z^k+\sigma(A\bar x^k-y)}{1+\sigma}$；$x^{k+1}=S_{\tau\lambda}(x^k-\tau A^\top z^{k+1})$；$\bar x^{k+1}=2x^{k+1}-x^k$，$\tau\sigma\|A\|^2<1$ | 2 matvec/rmatvec | $\tau,\sigma$（理论设定） |
| **CD** | coordinate descent | $r=y-Ax$；$x_j^+=S_\lambda(a_j^\top(r+a_jx_j))/\|a_j\|^2$；$r\leftarrow r-a_j(x_j^+-x_j)$ | 每 sweep $O(mn)$（dense） | 扫描顺序 |
| **OMP** | greedy | $S^{k+1}=S^k\cup\{\arg\max_j\lvert a_j^\top r^k\rvert\}$；$x_S^{k+1}=\arg\min\|A_Sx_S-y\|_2$；更新残差 | $O(kmn)$（naive） | 停止准则（$k$ 或噪声） |
| **LassoLars**（参考） | homotopy/LARS | 精确解路径，用作小规模正确性验证与 $F^\star$ | $O(n^3)$ 级 | 无 |

**实现注意**：

- ISTA/FISTA 的步长用 $1/L$，$L$ 由 power iteration 估计（50–100 iter，相对误差 $10^{-6}$）；所有方法共享同一个 $L$。
- ADMM 的 $x$-update 预分解 $(A^\top A+\rho I)$：$n=4096$ 时 Cholesky 约 0.3–0.5 s、内存约 134 MB；$n=16{,}384$ 不预分解（改用 CG 或不做 ADMM）。
- PDHG 取 $\tau=\sigma=0.99/\sqrt{L}$，满足 $\tau\sigma L<1$；不做额外调参。
- CD 只用于 dense $A$ 且 $n\le4096$；因为 per-coordinate residual update 需要列访问，transform operator 不适合直接 CD。
- OMP 需要 $k_{\max}$ 或噪声水平；相变实验给 oracle $k$，报告明确标注这是“给 greedy 方法的 oracle 信息”，并讨论公平性。
- 参考解：小规模用 `sklearn.linear_model.LassoLars`（或 `Lasso` with tight tol）验证目标值和 support；大规模用最长运行的 FISTA/SAR-FISTA 作为 $F^\star$ 参考。

### 4.3 Proposed method: SAR-FISTA

**全称**：Safeguarded Adaptive-Restart FISTA（带安全保护的 Barzilai–Borwein 步长、自适应重启与 continuation）。

**动机**：FISTA 的 $O(1/k^2)$ 是 worst-case；在病态/强凸区间，固定步长 $1/L$ 会被 $\kappa=L/\mu$ 拖慢。实践中的三个加速手段是：

1. **BB 步长**：用最近两步的曲率信息自适应选择步长，常比 $1/L$ 大很多；
2. **adaptive restart**：momentum 在强凸/局部二次区域会过冲，重启可恢复线性收敛；
3. **continuation**：从大的 $\lambda$（容易解、稀疏）逐步 warm-start 到目标 $\lambda$，减少总迭代数。

SAR-FISTA 把三者组合，并加一个**support debiasing** 的后处理（对所有方法都可用，单独消融）。

#### 4.3.1 伪代码

```text
Input: A, y, λ_target, x0 = 0, max_iter, tol
L  ← power_iteration(A)                  # ||A||_2^2
α  ← 1/L; t ← 1; x ← x0; x_prev ← x0
λ_path ← geometric path from λ_max = ||A^T y||_∞ down to λ_target (J steps)
for each λ in λ_path:                     # continuation; last one is target
    x ← solve_lasso_SAR_FISTA(A, y, λ, x, α, max_iter_inner)
return x

solve_lasso_SAR_FISTA:
  for k = 0,1,...,max_iter:
      β ← (t - 1)/t                      # t is the previous step's t
      y_k ← x + β (x - x_prev)
      g ← A^T(A y_k - y)
      if k ≥ 1 and <s,z> > 0:            # s = y_k - y_{k-1}, z = g_k - g_{k-1}
          α_bb ← <s,s>/<s,z>             # BB1; both differences on the SAME sequence
          α ← clip(α_bb, α_min, α_max)   # (extrapolated points — A3 consistency fix)
      # safeguarded proximal step: backtrack until descent/majorization holds
      for b = 1..B:
          x_new ← S_{αλ}(y_k - α g)
          if F(x_new) ≤ F(y_k) + <g, x_new - y_k> + ||x_new - y_k||²/(2α):
              break
          α ← α/2
      # adaptive restart: gradient scheme and/or function scheme
      if <y_k - x_new, x_new - x> > 0 or F(x_new) > F(x):
          t ← 1
          x_new ← S_{αλ}(x - α A^T(Ax - y))
      t_new ← (1 + sqrt(1 + 4 t²))/2
      x_prev, x, t ← x, x_new, t_new
      if KKT(x) ≤ tol: break
  return x
```

#### 4.3.2 组件说明与“新颖性”边界

- **BB 步长**（Barzilai–Borwein, 1988）：不是新方法；ABB-FISTA 已有（Scheinberg–Goldfarb–Bai, 2014）。本设计的贡献是**组合 + 系统消融**，不是声称新的 worst-case 定理。
- **Restart**：O'Donoghue–Candès (2015) 的 gradient scheme；函数值重启是常见补充。
- **Continuation**：warm-start 的 $\lambda$ path，Lasso 的标准技巧（Friedman et al., 2010；Xiao–Zhang, 2013）。
- **Support debiasing**：对 $\hat S=\{j:|\hat x_j|>\tau\}$ 解最小二乘 $\min_{x_{\hat S}}\|A_{\hat S}x_{\hat S}-y\|_2^2$；这是 Lasso 的经典去偏步骤。**对全部方法统一应用**，并同时报告 raw 与 debiased 结果；不作为 SAR-FISTA 的独占优势。
- **诚实声明**：SAR-FISTA 沿用 ABB-FISTA 的 backtracking + descent 框架；在凸性、步长保护与 restart 条件下算法稳定收敛，但本报告**不证明**新的 worst-case 率，也**不声称**比 FISTA 更好的 $O(1/k^2)$。报告将用经验收敛率、time-to-tolerance、条件数 sweep 来评估其实际收益，并明确这一点。

#### 4.3.3 失效模式

- BB 步长在非二次/噪声很大时可能震荡；backtracking 和 restart 是必要的安全网。
- continuation 的中间 $\lambda$ 若太粗，warm-start 收益下降；$J=8$ 是默认。
- support debiasing 在 $|\hat S|>m$ 时是欠定最小二乘；此时用 LSQR 的最小范数解，或跳过 debiasing 并记录。
- 若 $\lambda$ 太小（接近 BP），所有 first-order 方法都会变慢；这是问题本身的条件数问题，不是某个算法的 bug。

### 4.4 Computational complexity

| 方法 | 每 iter/扫 | 预处理 | 内存 | 适用规模 |
|---|---|---|---|---|
| ISTA/FISTA/FISTA-R | $O(mn)$ dense；transform operator 为 $O(n\log n+m)$ | $O(n)$ power iteration | $O(n+m)$ | 全规模 |
| SAR-FISTA | 同 FISTA + 偶尔 LSQR debias $O(m\lvert S\rvert^2)$ 或 $O(m\lvert S\rvert)$/iter | 同上 | $O(n+m+\lvert S\rvert)$ | 全规模 |
| ADMM | $O(mn+n^2)$（缓存因子） | $O(n^3)$ 一次 | $O(n^2)$ | $n\le4096$ |
| PDHG | $O(mn)$ | 无 | $O(n+m)$ | 全规模 |
| CD | $O(mn)$/sweep | 无 | $O(n+m)$ | dense，$n\le4096$ |
| OMP | $O(kmn)$ naive；QR 更新可降 | 无 | $O(mk)$ | 低稀疏 |
| LassoLars | 路径 $O(n^3)$ 级 | 无 | $O(n^2)$ | $n\le256$ 验证 |

### 4.5 Convergence guarantees（报告中列表并注明假设）

| 方法 | 假设 | 保证 | 备注 |
|---|---|---|---|
| ISTA | $f$ convex, $\nabla f$ $L$-Lipschitz, step $\le1/L$ | $F(x_k)-F^\star\le L\|x_0-x^\star\|^2/(2k)$ | 次线性 |
| FISTA | 同上 | $F(x_k)-F^\star\le 2L\|x_0-x^\star\|^2/(k+1)^2$ | 非单调 |
| FISTA-R | 强凸（$\mu>0$）或局部强凸 | 线性收敛（适当 restart） | 强凸时 $\mu$-条件数依赖 |
| SAR-FISTA | 凸 + backtracking（沿用 ABB-FISTA 框架） | 框架假设下收敛；经验加速 | 不声称新的 worst-case 率；以实证为主 |
| ADMM | closed proper convex $f,g$；$\rho>0$ | 全局收敛；$O(1/k)$ ergodic | 线性收敛需额外条件（Deng–Yin） |
| PDHG | $\tau\sigma\|A\|^2<1$ | 全局收敛；$O(1/k)$ ergodic gap | 强凸时可加速 |
| CD | 凸、可分块、适当条件 | 全局收敛（Tseng, 2001） | RSC 下线性 |
| OMP | RIP/coherence | 无噪声、低稀疏时精确恢复 | 无 Lasso 全局目标保证 |

**理论上的条件数**：注意 Lasso 在 $m<n$ 时**不**强凸（$A^\top A$ 秩亏）；对强凸二次 $f$，梯度法收敛因子才是 $(1-\mu/L)^k=(1-1/\kappa)^k$。本实验的条件数定义为测量矩阵的谱条件数 $\kappa_A=\sigma_{\max}(A)/\sigma_{\min}(A)$；目标在真实支撑 $S$ 上的有效条件数 $L/\mu_{\rm RSC}\in[1,\kappa_A^2]$，其中 $\mu_{\rm RSC}=\sigma_{\min}(A_S)^2\ge\sigma_{\min}(A)^2$（列子矩阵奇异值的交错性质）。restart 的线性收敛只在局部强凸/quadratic growth 假设下成立（O'Donoghue–Candès）。E5c 用 $\kappa_A\in\{10,10^2,10^3,10^4\}$ 验证迭代数对条件数的敏感性，并观察 restart/BB 是否降低之。

---

## 5. Experimental environment, data, and protocol

### 5.1 Hardware and software（本机实测）

| 项目 | 配置 |
|---|---|
| Machine | ASUS ROG Strix G16 G614PR |
| OS | Windows 11 Home China, 10.0.26200, 64-bit |
| CPU | AMD Ryzen 9 8940HX, 16 cores / 32 logical processors, ~2.4 GHz base |
| RAM | 32 GB（31,959 MB 可见；设计时可用约 15 GB） |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop, 12,227 MiB, driver 621.40, CUDA UMD 13.5 |
| Python | 3.13.5 (Anaconda, `D:\anaconda\python.exe`) |
| Key libs | NumPy 2.1.3, SciPy 1.15.3, scikit-learn 1.6.1, scikit-image 0.25.0, PyWavelets 1.8.0, matplotlib 3.10.0, pandas 2.2.3 |
| Disk | C: 782 GB total, ~451 GB free |
| LaTeX | 本机无 `pdflatex`；用 Overleaf 编译 NeurIPS 2025 模板 |

**GPU 使用决策**：当前 PyTorch 是 CPU-only（2.7.1+cpu），CuPy 未安装。本实验的矩阵规模（$n\le16{,}384$，$m\le4{,}096$）用 NumPy/SciPy + 32 线程 BLAS 足够；GPU 的 kernel launch / transfer 开销对这类中小规模迭代不一定划算。**不安装 CUDA 版 PyTorch，不引入新依赖**，保证 24 小时内可复现。若时间允许，可在 Discussion 中提“GPU port as future work”。

### 5.2 Datasets（全部公共）

| 数据集 | 内容 | 获取方式 | 用途 | 规模 |
|---|---|---|---|---|
| Synthetic sparse | $x^\star$ $k$-sparse, Gaussian nonzero entries; $A$ Gaussian | 代码生成（seeded） | 相变、收敛、条件数 | $n\in\{256,512,1024\}$ |
| **Olivetti Faces** | 400 张 64×64 灰度人脸，40 人 ×10 | `sklearn.datasets.fetch_olivetti_faces(data_home='data')`；已缓存 1.4 MB | 真实图像主实验 | 400 张 |
| **scikit-image** | camera (512×512), astronaut, brick, grass, shepp_logan_phantom | `skimage.data`，随包安装，公共领域 | 自然图像/128×128 patch；Shepp-Logan 作 S3 demo | 4 张 ×5 patches + phantom |
| MNIST（可选） | 28×28 手写数字 | `fetch_openml('mnist_784')`（网络可用） | 若时间允许的额外数据 | 最多 1,000 张 |

**预处理**：

- 灰度化（Olivetti 本身灰度；自然图像转灰度），缩放到 $[0,1]$，float64。
- Olivetti 原生 64×64；自然图像 resize/center-crop 到 128×128，取 5 个不重叠/随机 patch。
- 不做 per-image 均值中心化（避免“已知均值”的额外假设）；wavelet 近似子带参与 $\ell_1$ 惩罚。若 DC 收缩明显影响 PSNR，在报告中报告并讨论；debiasing 会部分修正。
- 固定 split：Olivetti **按 subject 划分**（fetch 返回按 40 人×10 张排序）：subject 0–1 → validation 20 张（调 $\lambda$/$\rho$），subject 2–11 → test 100 张（报告）；其余不参与调参——避免同一人的脸同时出现在 val/test。自然图像 validation 4 patches（每图 1 个），test 16 patches。
- 随机种子：数据 split、测量矩阵、mask、solver 初始化各自独立 seeded。

### 5.3 Sensing operators and bases

| 编号 | 稀疏基 $\Psi$ | 测量 $\Phi$ | 说明 |
|---|---|---|---|
| S1 | 2D DCT (orthonormal) | Gaussian $\mathcal N(0,1/m)$ | 教科书 CS 设置；incoherence 好 |
| S2 | db4 orthogonal wavelet, level 4, periodization | Gaussian $\mathcal N(0,1/m)$ | 自然图像更稀疏 |
| S3 | db4 wavelet | variable-density partial DCT mask | 结构化采样；接近 CS-MRI |
| S4（可选） | db4 wavelet | partial Fourier mask | 若实现复数算子；否则跳过 |

**Partial-DCT mask 生成**（可复现）：

1. 目标采样数 $m=\lceil\delta N\rceil$。
2. 保留中心 $r\times r$ 低频块，$r=\lfloor\sqrt{0.5m}\rfloor$（约一半测量给低频）。
3. 其余 $m-r^2$ 个位置从高频区域均匀随机抽取（无放回）。
4. 若低频块超过 $m$，按距离中心排序取前 $m$ 个。
5. 固定 mask seed；报告实际 $\delta=m/N$。

**算子实现与验证**：

- `A(x) = Phi(Psi.T(x))`，`AT(y) = Psi(Phi.T(y))`；Gaussian $\Phi$ 为 dense，partial-DCT $\Phi$ 为 mask + `dctn`。
- **adjoint test**：随机 $x,y$，检查 $|\langle Ax,y\rangle-\langle x,A^\top y\rangle|/(\|Ax\|\|y\|)<10^{-10}$。
- **perfect reconstruction test**：$\Psi^\top\Psi u=u$ 误差 $<10^{-12}$。
- **$L$ 估计**：power iteration；与 `np.linalg.norm(A,2)**2`（小规模）对比，相对误差 $<10^{-4}$。
- **禁止**：不要构造 $n\times n$ 的 $\Psi$ 稠密矩阵（$n=16{,}384$ 时 2 GB）；全部用 operator。

### 5.4 Experimental protocol（公平性）

1. **统一实例**：同一 $(A,y,\lambda)$ 喂给所有 solver；同一 $L$、同一 stopping tolerance、同一 max iterations/time cap。
2. **统一调参预算**：每个方法最多 5 组配置，在 validation 上选最优；grid 见 §5.5。禁止在 test 上调参。
3. **统一 seed**：每个实例 5 个测量/噪声 seed（synthetic）或 3 个 mask seed（images）；报告 mean ± std 和 95% bootstrap CI。
4. **停止准则**：主准则为相对目标 gap $\le10^{-8}$（以统一 $F^\star$ 参考）或 KKT $\le10^{-4}$；图像实验另设固定 1,000 iter 预算，报告固定预算下的 PSNR 和 time-to-tolerance。
5. **失败处理**：NaN/Inf、目标值超过初始值 $10^6$ 倍、或超时记为 failure；报告 failure rate，不静默丢弃。
6. **计时**：`time.perf_counter()`；先 warm-up 1 次，per-iteration timing 取 3 次中位数；长实验单次运行，报告 BLAS 线程数。默认 32 线程；另做 1 vs 32 线程的小实验（E6）。
7. **日志**：每次 run 写一行 CSV/JSON（config hash、seed、solver、iter、time、objective、KKT、dual gap、E_rel、PSNR、SSIM、support size、`stop_reason`、`status`）；迭代历史存 `results/raw/hist/*.npz`；所有图从 raw CSV/npz 生成，不手工抄数。
8. **参考解**：小规模用 LassoLars；大规模用 SAR-FISTA 20k iter + KKT 检查，作为 $F^\star$。若各方法得到的 $F$ 低于参考值，更新参考值并重算 gap（记录）。

### 5.5 Default hyperparameters

| 参数 | 默认值 | 说明 |
|---|---|---|
| $n$ (synthetic) | 256 / 512 / 1024 | 按实验 |
| $m/n$ | 0.1–0.9 | 相变网格 |
| $k/m$ | 0.05–0.5 | 相变网格 |
| $\lambda$ | $\rho\lambda_{\max}$, $\rho\in\{10^{-4},3\cdot10^{-4},10^{-3},3\cdot10^{-3},10^{-2},3\cdot10^{-2}\}$ | validation 选一个，所有 solver 共用 |
| $L$ | power iteration 100 iter | 共享 |
| ISTA/FISTA step | $1/L$ | 理论 |
| FISTA-R restart | gradient criterion | 固定 |
| SAR BB clip | $[10^{-3}/L,\,10^{3}/L]$ | 安全范围 |
| SAR backtracking | 最多 20 次减半 | 保证 descent |
| SAR continuation | $J=8$ geometric | 从 $\lambda_{\max}$ 到 target |
| SAR debias threshold | $\tau=10^{-4}\|\hat x\|_\infty$ | 若 $\lvert\hat S\rvert>m$ 用 LSQR |
| ADMM $\rho$ | $\{0.01L,0.1L,L,10L\}$ | validation 选 |
| PDHG $\tau=\sigma$ | $0.99/\sqrt{L}$ | 理论 |
| CD sweeps | 最多 2,000 | dense only |
| OMP stop | $k_{\max}$ 或 $\|r\|_2\le\sigma\sqrt m$ | 相变给 oracle $k$ |
| max iter | ISTA 20k；FISTA/SAR/ADMM 5k；PDHG 10k | 超时 300 s |
| image fixed budget | 1,000 iter | 所有 solver 相同 |

---

## 6. Experiment matrix

**总表**

| ID | 问题 | 数据 | 方法 | 主要指标 | 图/表 | 优先级 | 预计耗时 |
|---|---|---|---|---|---|---|---|
| E1 | 实现是否正确？ | 小 synthetic + 小图像 | 全部 | 目标差、KKT、adjoint、重建误差 | 表（附录） | P0 | 10 min |
| E2 | 收敛率与 time-to-tolerance | synthetic $n=1024$ | ISTA/FISTA/FISTA-R/SAR/ADMM/PDHG/CD/OMP | gap vs iter/time、经验斜率 | Fig. 2 | P0 | 20 min |
| E3 | 相变边界 | synthetic $n=256$ | 上述（OMP 单列） | success probability heatmap | Fig. 1 | P0 | 30 min |
| E4 | 真实图像恢复 | Olivetti + natural | FISTA/FISTA-R/SAR/ADMM/PDHG/CD | PSNR/SSIM、visual | Fig. 3–4 | P0 | 60 min |
| E5 | 噪声/$\lambda$/条件数稳定性 | synthetic + Olivetti | ISTA/FISTA/SAR/ADMM/PDHG | $E_{\rm rel}$、failure、iter vs $\kappa$ | Fig. 5 | P1 | 25 min |
| E6 | 计算复杂度/scaling | synthetic + 128×128 | FISTA/SAR/PDHG/ADMM | time/iter、memory、thread scaling | Fig. 6a | P2 | 15 min |
| E7 | 组件消融 + support 稳定性 | synthetic + Olivetti | FISTA → +restart → +BB → +cont → +debia | time-to-tol、PSNR、churn | Fig. 6b + 表 | P0 | 25 min |

> P0 = 必须完成；P1 = 强烈建议；P2 = 时间允许再做。总计约 3–4 h（含调试余量）。

### E1 — Correctness and validation（P0）

**目的**：在跑大规模实验前，确认算子、prox、$L$、solver 都正确。

**步骤**：

1. Adjoint test、perfect reconstruction test、$L$ 对比。
2. 小规模 $n=128,m=64,k=5$：比较 ISTA/FISTA/ADMM/PDHG/CD 与 `sklearn.linear_model.Lasso`（tight tol）的 $F_\lambda$ 和 KKT；要求相对差 $<10^{-5}$。
3. 图像：64×64 Olivetti，S1/S3，跑 100 iter，确认 PSNR 合理（不是 5 dB 这种“基相同”的错误）。
4. 保存 `results/tables/E1_validation.csv`。

**通过标准**：所有 solver 的最终 KKT $<10^{-3}$；目标值与参考差 $<10^{-5}$；adjoint 误差 $<10^{-10}$。若不通过，先修 bug，不进入 E2。

### E2 — Convergence and empirical rate（P0）

**设置**：$n=1024,m=512,k=50$，Gaussian $A$，noise-free，$\lambda=10^{-4}\lambda_{\max}$；5 seeds；max iter：ISTA 20k，FISTA/SAR/ADMM 5k，PDHG 10k，CD 2k sweeps，OMP 到 $k=50$。

**输出**：

- (a) $\log_{10}(F-F^\star)$ vs $\log_{10}k$（前 80% 迭代），标注拟合斜率；ISTA 期望 $\approx-1$，FISTA $\approx-2$，ADMM/PDHG $\approx-1$。
- (b) 同一数据 vs wall-clock（秒），展示 per-iteration cost 的差异。
- (c) KKT residual vs iter。
- (d) support churn vs iter（为 E7 铺垫）。
- 表：iter/time to KKT $10^{-4}$、最终 $E_{\rm rel}$、final $F$。

**预期**：FISTA/SAR 在高精度阶段明显快于 ISTA/ADMM/PDHG；CD 早期快但高精度慢；OMP 在无噪声 $k=50$ 时精确恢复（$E_{\rm rel}\sim10^{-15}$），但没有连续的 $F$ 曲线。**要报告“OMP 有 oracle $k$”的 caveat**。

### E3 — Phase transition（P0）

**设置**：$n=256$；$\delta=m/n\in\{0.1,0.2,\dots,0.9\}$（9 个）；$\rho=k/m\in\{0.05,0.1,\dots,0.5\}$（10 个）；每个 cell 10 seeds；noise-free；$\lambda=10^{-4}\lambda_{\max}$；max 2,000 iter（除参考外）。

**成功判据（v1.2 修订）**：$E_{\rm rel}\le10^{-3}$ 且 KKT $\le10^{-4}$（凸方法）；OMP 只用 $E_{\rm rel}$（OMP 的 LS 解在支撑上梯度为 0 而非 $\lambda\,\mathrm{sign}$，KKT 判据对它不适用——其归一化 KKT 恒为 1）。每个 cell 的成功率 = 成功次数/10。**注意**：原 v1.0 的“support F1 $=1$”判据在实践中不可行——$\lambda=10^{-4}\lambda_{\max}$ 的 Lasso 解会保留幅值 $\sim10^{-4}$ 的虚假微小支撑项（实测 ρ≥0.15 时 F1≈0.86–0.99 而非 1），它测量的是“有限 λ 下精确支撑”而非恢复能力；support F1 改为**次级热图**单独报告。若到达 max iter 但 KKT 仍大，记为 failure 并单独报告 “non-converged” 比例，避免把“没算完”误判为“方法差”。

**输出**：每个方法一张 heatmap（或 2×4 拼图，共享 colorbar）；叠加 50% success contour；报告每个方法的“相变边界”与失败区域。**另跑一条高预算参考**（FISTA 20k iter）作为 Lasso 估计器本身的相变边界，与各方法边界叠加对比——这是 H2（“差异是统计性的还是计算性的”）的直接证据。

**预期**：

- 所有凸方法共享同一估计器，边界应接近；差异主要来自是否收敛到足够精度（在边界附近，慢算法可能被 max iter 截断而显得差——这是一个重要的实验偏差，需要在报告中讨论并用 KKT 过滤）。
- OMP 在低 $\rho$、高 $\delta$ 区域很好，但在高 $\rho$ 或相干性下边界收缩。
- 该实验回答“算法差异是统计的还是计算的”。

**运行时控制**：若超过 30 min，减为 $\delta$ 8 个 × $\rho$ 8 个 × 3 seeds；在报告中注明。

### E4 — Real image reconstruction（P0）

**设置**：

- Olivetti：100 test images，64×64；sampling rates $\delta\in\{0.1,0.25,0.5\}$；3 个 mask seeds；S1（Gaussian+DCT）、S2（Gaussian+db4）、S3（partial-DCT+db4）。
- 自然图像：16 个 128×128 test patches；$\delta\in\{0.25,0.5\}$；S2/S3；FISTA/SAR/PDHG（ADMM 只跑 64×64；CD 只跑 dense S1/S2 64×64）。
- **Shepp-Logan phantom**（skimage 自带，128×128，零下载）：S3，$\delta\in\{0.25,0.5\}$，作为 partial-DCT 压缩感知的经典 demo 面板（sparse MRI 同款实验设置）。
- $\lambda$ 在 validation 上**按 (sensing, basis, δ) 组合**分别按 PSNR 选（避免全局 λ 失配污染 H6），同一组合内所有 solver 共用；固定 1,000 iter 预算；另报告 KKT $10^{-4}$ 的 time-to-tolerance。

**输出**：

- Fig. 3：一张人脸（64×64）+ 一张自然图像（128×128）；人脸行 = original / FISTA / FISTA-R / SAR / ADMM / PDHG，列 = 10% / 25% / 50%；自然图行 = original / FISTA / FISTA-R / SAR / PDHG（不含 ADMM），列 = 25% / 50%；每格标 PSNR/SSIM。
- Fig. 4：PSNR/SSIM vs $\delta$ 曲线（mean ± 95% CI），按 sensing/basis 分组；runtime-quality scatter（time-to-tolerance vs PSNR）。
- 表：各方法在 $\delta=0.25$ 的 PSNR/SSIM/time；raw vs debiased。

**预期**：wavelet 优于 DCT（自然图像/人脸）；partial-DCT 在低 $\delta$ 可能因低频保留而接近 Gaussian，但高 $\delta$ 时 Gaussian 更好；SAR 与 FISTA 收敛后应接近同一 Lasso 解，固定预算下的 PSNR 差异反映**收敛速度**而非不同的统计估计器；SAR 的 time-to-tolerance 应更短；debiasing 提升 PSNR，尤其高 $\delta$。**不要过度承诺 SOTA**；64×64、固定基的 PSNR 在 low-20s dB（25%）是正常的（见 Appendix C）。

### E5 — Noise, $\lambda$, and conditioning stability（P1）

**E5a 噪声**：$n=512,m=256,k=20$；$\sigma_{\rm rel}\in\{0,0.01,0.05,0.1\}$（相对 $\|y\|$，实际 $\sigma=\sigma_{\rm rel}\|y\|$）；5 seeds；$\lambda=\alpha\sigma\sqrt{2\log n}$，$\alpha\in\{0.5,1,2\}$ 在 validation 选；$\sigma=0$ 时用 $\lambda=10^{-4}\lambda_{\max}$（噪声公式退化，单独处理）；方法含 **OMP**（停止 $\|r\|_2\le\sigma\sqrt m$）；指标 $E_{\rm rel}$、support F1、failure rate。

**E5b $\lambda$ 敏感性**：固定一个 synthetic 实例 + 一个 Olivetti 子集；$\lambda/\lambda_{\max}\in\{10^{-5},10^{-4},10^{-3},10^{-2},10^{-1}\}$；画 $E_{\rm rel}$/PSNR vs $\lambda$ 的 U 形曲线；标出每个方法达到最优的 $\lambda$ 区间宽度（稳定性）。

**E5c 条件数**：构造 $A=U\Sigma V^\top$（$U$: $m\times m$ 正交、$V$: $n\times m$ 正交、$\Sigma$ 对角且对数均匀，$\sigma_{\max}=1$，$\sigma_{\min}=1/\kappa_A$），$m=128,n=256,k=10$，$\kappa_A\in\{10,10^2,10^3,10^4\}$；noise-free；3 seeds；记录 iter/time to KKT $10^{-4}$。**注意**：$m<n$ 时 $A^\top A$ 秩亏，Lasso 无全局强凸性；$\kappa_A$ 是测量矩阵的谱条件数，目标在真实支撑 $S$ 上的有效条件数 $L/\mu_{\rm RSC}\in[1,\kappa_A^2]$（$\mu_{\rm RSC}=\sigma_{\min}(A_S)^2$）。画 iter vs $\kappa_A$（log-log），比较 ISTA/FISTA/FISTA-R/SAR/ADMM/PDHG；预期 ISTA/FISTA 的迭代随 $\kappa_A$ 增长，restart/BB 更平。E5c 只报 KKT/iter（$x^\star$ 可能含 $A$ 零空间分量，$E_{\rm rel}$ 在此实验无意义）。

**输出**：Fig. 5 三联图；表（failure rate、最优 $\lambda$ 区间）。

### E6 — Computational scaling and hardware（P2）

**设置**：

- $n\in\{256,1024,4096,16{,}384\}$，$m=0.25n$；dense Gaussian 用于 $n\le4096$；$n=16{,}384$ 用 128×128 partial-DCT operator（S3）。
- 方法：FISTA、SAR、PDHG；ADMM 仅 $n\le4096$；测量 per-iteration time（median of 3）、peak memory（`tracemalloc`）、time-to-KKT。
- 线程：`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` 设为 1 和 32，各测一次；报告 speedup。
- 拟合 time/iter vs $n$ 的斜率：dense 期望 $\approx2$（$O(mn)$），operator 期望 $\approx1$（$O(n\log n)$ 近似）；报告实际值。

**输出**：Fig. 6a（log-log scaling）；表（memory、thread speedup）。

### E7 — Ablation and support stability（P0）

**变体**：

| 变体 | 描述 |
|---|---|
| A0 | FISTA，固定 $1/L$ |
| A1 | A0 + gradient restart |
| A2 | A1 + safeguarded BB |
| A3 | A2 + $\lambda$-continuation（= SAR-FISTA） |
| A4 | A3 + support debiasing（post-processing） |

**设置**：synthetic $n=1024,m=512,k=50$（5 seeds）+ Olivetti 64×64 20 张（3 masks，$\delta=0.25$，S2）。指标：iter/time to KKT $10^{-4}$、final $E_{\rm rel}$、PSNR（图像）、support churn、support 稳定所需 iter。

**输出**：

- Fig. 6b：消融条形图（time-to-tolerance 与 PSNR 两个 panel），误差棒为 seed std。
- 表：每个组件的增量贡献；debiasing 的 raw vs debiased PSNR。
- 分析：support churn 曲线；定义“stabilization iteration” = 连续 10 iter churn $<10^{-3}$ 的首个 iter；报告其与 time-to-tolerance 的 Spearman 相关。

**预期**：restart 在中等精度贡献最大；BB 在病态/高精度贡献最大；continuation 在 $\lambda$ 小的时候贡献最大；debiasing 提升 PSNR 但对 support F1 可能中性/略负。**负结果也要报告**。

---

## 7. Result presentation plan

### 7.1 Figures

| 图 | 内容 | 关键信息 |
|---|---|---|
| Fig. 1 | 相变 heatmaps（2×4）或 boundary overlay | 凸方法边界接近；OMP 在噪声/相干性下收缩 |
| Fig. 2 | (a) gap vs iter log-log；(b) gap vs time；(c) KKT；(d) support churn | 理论率 vs 经验率；per-iter cost |
| Fig. 3 | 图像重建面板（人脸 + 自然图） | 视觉质量；PSNR/SSIM |
| Fig. 4 | PSNR/SSIM vs sampling rate；time-quality scatter | 真实数据统计；debiasing |
| Fig. 5 | (a) $E_{\rm rel}$ vs noise；(b) $E_{\rm rel}$/PSNR vs $\lambda$；(c) iter vs $\kappa$ | 稳定性与失效 |
| Fig. 6 | (a) scaling log-log；(b) ablation bars | 复杂度与组件贡献 |

### 7.2 Tables

| 表 | 内容 |
|---|---|
| Table 1 | 算法总览：类别、更新、state、per-iter 复杂度、收敛保证 |
| Table 2 | 数据/测量/超参数/调参预算 |
| Table 3 | Synthetic 结果：time-to-tol、final $E_{\rm rel}$、KKT、failure |
| Table 4 | Image 结果：PSNR/SSIM/time（$\delta=0.25$），raw vs debiased |
| Table 5（可选） | Ablation 增量表 |

### 7.3 Statistical analysis

- 每个设置 ≥3 seeds；报告 mean ± std 和 95% bootstrap CI（1,000 resamples）。
- 成对比较（同一实例上的 time-to-tolerance）用 Wilcoxon signed-rank；多重比较用 Holm 校正；报告 effect size（ratio 或 Cliff's delta）。
- 不以“最好 seed”报告；不删失败 run。
- 相变图每个 cell 5 seeds，报告成功率；边界不确定性用 bootstrap 或增加 seeds（若时间允许）。

### 7.4 Visualization standards

- 色盲友好 palette（Okabe–Ito）；线型区分方法；图字体 8–9 pt；矢量 PDF。
- 所有图由 `src/make_figures.py` 从 `results/raw/*.csv` 生成；不手工编辑数据。
- 图像 panel 固定 `vmin=0,vmax=1`；PSNR/SSIM 标在子图标题。
- 收敛图用 log-log；线性阶段另给半对数图；标注拟合区间，避免用机器精度段拟合斜率。

---

## 8. Expected findings and hypotheses（可被证伪）

| 编号 | 假设 | 理由 | 若被证伪说明什么 |
|---|---|---|---|
| H1 | FISTA/SAR 在高精度阶段显著快于 ISTA/ADMM/PDHG（iter 和 time） | 加速率 $O(1/k^2)$；ADMM/PDHG 为 $O(1/k)$ | 有限精度/噪声/实现开销可能抹平理论优势 |
| H2 | 凸方法共享相变边界；差异主要是计算而非统计 | 它们解同一凸问题 | 若边界不同，说明未收敛/调参偏差，需用 KKT 过滤 |
| H3 | OMP 在无噪声低 $\rho$ 区域精确，噪声/高 $\rho$ 时崩溃 | greedy 无全局目标；需 RIP/coherence | OMP 的适用边界比理论更宽/更窄 |
| H4 | restart/BB 的收益随 $\kappa_A$ 增大而增大 | 条件数驱动 momentum 过冲/步长失配；restart 在局部强凸/quadratic growth 假设下恢复线性收敛 | 收益主要来自 continuation 或 per-iter 成本 |
| H5 | debiasing 提升 PSNR 1–3 dB，但对 support F1 中性或略负 | Lasso 的 $\ell_1$ 偏差 | 若 PSNR 不升，说明 support 估计不准 |
| H6 | wavelet 优于 DCT on natural images；partial-DCT 在低 $\delta$ 有竞争力 | 自然图像 wavelet 稀疏；低频保留 | incoherence/结构比稀疏度更重要 |

报告中每个假设都要有对应的图/表；不把“预期”写成“结论”。

---

## 9. Risks and mitigations

| 风险 | 影响 | 缓解 |
|---|---|---|
| 24 h 时间不够 | 无法完成全部实验/写作 | P0 优先（E1–E4, E7）；E5/E6 可缩水；先写报告骨架 |
| 实现 bug（算子/步长） | 所有结果错误 | E1 强制通过；adjoint/perfect reconstruction/与 sklearn 对比；单元测试 |
| 直接对系数掩码导致“假 CS” | PSNR 极低（~5 dB） | 统一 $A=\Phi\Psi^\top$；E1 检查 PSNR 合理性 |
| ADMM 在 $n=4096$ 内存/时间高 | 跑不动 | 缓存 Cholesky；$n\le4096$；更大规模用 PDHG/SAR |
| CD 在 transform operator 上慢 | 无法比较 | CD 仅 dense $n\le4096$；报告中说明 |
| OMP 需要 oracle $k$ | 不公平 | 明确标注；另给 noise-level stopping 版本（若时间） |
| 相变实验太慢 | 30 min 超时 | 缩小 $\delta/\rho$/seeds；先跑粗网格，再加密边界 |
| 真实图像 PSNR 不高 | 看起来“效果差” | 这是固定基 + 低采样率的正常现象；报告聚焦算法比较；用 debiasing/wavelet 改善；不承诺 SOTA |
| 调参泄漏 test | 结果不可信 | 固定 validation/test split；所有 $\lambda$/$\rho$ 只在 validation 选 |
| BLAS 线程影响计时 | 排名不稳 | 固定线程；报告线程数；per-iter 计时取中位数；另做 1 vs 32 线程 |
| Windows 路径/编码 | 脚本崩溃 | `pathlib`；`PYTHONIOENCODING=utf-8`；matplotlib `Agg` |
| 本机无 LaTeX | 无法编译 PDF | Overleaf NeurIPS 2025 模板；提前上传；下载 PDF 检查 |
| Canvas 截止前拥堵 | 迟交扣分 | 29 日 22:00 前提交第一版；之后可覆盖；保留本地 PDF |

---

## 10. Execution plan（2026-11-28 → 2026-11-29）

### 10.1 Hour-by-hour

> 起始时间按 2026-11-28 下午；实际可按当前进度平移。原则：**先跑通 P0，再写报告；实验与写作并行**。

| 时间段 | 任务 | 产出 |
|---|---|---|
| 28 日 14:00–15:00 | 建 repo、`requirements.txt`、config、数据加载、operators、adjoint/perfect reconstruction 测试 | `src/operators.py`, `tests/test_operators.py` |
| 15:00–18:00 | 实现 ISTA/FISTA/FISTA-R/ADMM/PDHG/CD/OMP；E1 正确性；与 sklearn 对比 | `src/solvers.py`, E1 表 |
| 18:00–19:00 | SAR-FISTA（BB + restart + continuation + debias）；单元测试 | `src/solvers.py` |
| 19:00–21:00 | E2 收敛 + E3 相变（先粗网格） | Fig. 2, Fig. 1 初稿 |
| 21:00–24:00 | E4 图像主实验（Olivetti S2/S3 + 自然图像） | Fig. 3/4 初稿 |
| 29 日 00:00–01:30 | E7 消融 + support churn | Fig. 6b + 表 |
| 01:30–03:00 | E5 噪声/λ/条件数 | Fig. 5 |
| 03:00–03:30 | E6 scaling（若时间） | Fig. 6a |
| 03:30–08:00 | 睡眠/缓冲（让长实验在后台跑） | — |
| 08:00–12:00 | 写报告：Abstract/Intro/Related/Formulation/Algorithms | 报告 60% |
| 12:00–15:00 | 写 Setup/Results/Discussion/Conclusion；整理图表 | 报告 90% |
| 15:00–18:00 | 补实验/补图；README；代码链接；复现检查 | 报告 100% 初稿 |
| 18:00–21:00 | 精读、压缩到 10 页、检查引用/格式/图注 | PDF 候选 |
| 21:00–22:00 | 上传 Canvas 第一版；验证保存；下载回读 | 已提交 |
| 22:00–23:30 | 缓冲：修 bug/补分析；可覆盖提交 | 最终版 |
| 23:30–23:59 | 最终检查（文件名、大小、页数、姓名/学号） | 完成 |

### 10.2 Minimum viable experiment（如果落后）

必须完成：**E1（正确性）+ E2（收敛）+ E3（相变，粗网格）+ E4（Olivetti S2，δ=0.25/0.5）+ E7（消融）**。这已经覆盖 rubric 的“convergence rate / stability / visualization / ablation”。E5/E6 可以只放一个小表或 Future Work。

### 10.3 并行策略

- 长实验（E3/E4）用 `python -m src.experiment_... --config ... > logs/... 2>&1 &` 后台跑；同时写报告/做图。
- 先跑“冒烟配置”（小 $n$、少 seeds）确认脚本无 bug，再跑正式配置；避免 30 分钟后才发现 CSV 列错。
- 每个实验脚本支持 `--smoke` 和 `--full`；`--smoke` <60 s。
- 所有 run 的结果立即落盘；不要在 notebook 里手动保存。

### 10.4 Submission details

- 文件名：`GivenName FamilyName+StudentID.pdf`（例：`San ZHANG+23039997r.pdf`，按作业要求）。
- 页数 ≤10；NeurIPS 2025 模板；PDF <20 MB；姓名/学号在开头。
- Canvas → Assignments/Individual Assignment；允许多次提交，以最后一次为准；提交后**重新下载确认**。
- 截止 29 日 23:59；迟交每天扣 20/100。建议 22:00 前完成首交。

---

## 11. Repository, code, and reproducibility

### 11.1 Directory structure

```text
COMP6704_Individual_Assignment/
├── EXPERIMENT_DESIGN.md          # this document
├── README.md                     # setup + one-command reproduction
├── requirements.txt              # pinned environment
├── configs/
│   ├── synthetic.json
│   └── images.json
├── data/
│   └── olivetti_py3.pkz          # cached public dataset (1.4 MB)
├── src/
│   ├── __init__.py
│   ├── data.py                   # load Olivetti / natural images / synthetic
│   ├── operators.py              # A, A^T, DCT/wavelet, masks, L estimation
│   ├── solvers.py                # ISTA/FISTA/FISTA-R/ADMM/PDHG/CD/OMP/SAR-FISTA
│   ├── metrics.py                # KKT, E_rel, PSNR, SSIM, support F1, churn
│   ├── experiment_synthetic.py   # E2/E3/E5
│   ├── experiment_images.py      # E4
│   ├── experiment_ablation.py    # E7
│   ├── experiment_scaling.py     # E6
│   └── make_figures.py           # CSV -> PDF figures
├── tests/
│   ├── test_operators.py         # adjoint, perfect reconstruction, L
│   └── test_solvers.py           # vs sklearn, KKT, monotone-ish checks
├── results/
│   ├── raw/                      # CSV/JSON per run
│   ├── figures/                  # PDF/PNG
│   └── tables/                   # CSV/Markdown
└── report/
    ├── main.tex                  # NeurIPS 2025 template
    ├── refs.bib
    └── figures/                  # symlink/copy from results/figures
```

### 11.2 README checklist（10% code 分）

- [ ] 项目一句话 + 报告标题/作者/学号占位。
- [ ] 环境：Python 3.13.5；`pip install -r requirements.txt`；说明所有包已在 Anaconda 环境安装。
- [ ] 数据：Olivetti 自动下载/缓存路径；skimage 自带；synthetic 无需下载。
- [ ] 一键复现：`python -m src.experiment_synthetic --config configs/synthetic.json --smoke`，再 `--full`；图像同理。
- [ ] 预计运行时间（本机 CPU）与硬件说明。
- [ ] 输出位置：`results/raw/*.csv`、`results/figures/*.pdf`。
- [ ] 随机性：所有 seed 在 config 中；如何设置 `PYTHONHASHSEED`/BLAS 线程。
- [ ] 测试：`pytest -q`（或 `python -m pytest`）。
- [ ] 代码结构简介 + 每个 solver 的入口。
- [ ] 许可证/引用（可选）。
- [ ] GitHub link（报告 abstract 脚注/末尾）。

### 11.3 Reproducibility rules

1. **Config-driven**：所有实验参数写入 JSON；CLI 只选择 config + `--smoke/--full`。
2. **Deterministic**：`numpy.random.default_rng(seed)`；不要用全局 `np.random.seed`；每个实验组件独立 seed。
3. **Record everything**：每次 run 的 config hash、git commit（若有）、Python/NumPy 版本、线程数、时间戳写入 CSV 第一行/JSON。
4. **No manual numbers**：报告中的表/图全部由脚本从 raw CSV 生成；`make_figures.py` 可重复。
5. **Fail loudly**：solver 返回 NaN/未收敛时写 `status=failed`，不要静默填 0。
6. **Unit tests**：E1 的检查作为 pytest；CI 可选（本地跑）。
7. **Environment pin**：`requirements.txt` 固定版本；README 写明 OS/CPU/线程。

### 11.4 Report compilation

- 本机没有 `pdflatex`/`latexmk`；使用 **Overleaf** + NeurIPS 2025 模板（`neurips_2025.sty`）。
- 提前在 Overleaf 建项目、上传图；检查页数（≤10）和 PDF 大小（<20 MB）。
- 若想本地编译：安装 MiKTeX/TinyTeX（约 10–30 min），但**不建议在截止日折腾环境**。
- 图用 PDF 矢量格式；照片面板可用 PNG（300 dpi），控制总大小。

---

## 12. Report outline (10 pages) and rubric mapping

### 12.1 Page budget

| Section | 页数 | 内容 |
|---|---|---|
| Title + abstract | 0.4 | 问题、方法、关键结果（数字留空，实验后填） |
| 1 Introduction | 0.9 | 动机、CS、RQ、贡献、与 group 的区别 |
| 2 Related work | 1.1 | CS 理论、proximal/splitting、加速/重启、基准与复现 |
| 3 Problem formulation | 1.1 | 测量模型、Lasso、KKT、RIP/相变、图像实例、指标 |
| 4 Algorithms | 1.9 | 统一框架、baselines、SAR-FISTA、复杂度表、收敛表 |
| 5 Experimental setup | 0.7 | 硬件、数据、算子、协议、调参 |
| 6 Results | 2.4 | E1–E7；图 6 张 + 表 4 张 |
| 7 Discussion & limitations | 0.4 | 规模、固定基、CPU-only、OMP oracle、失败模式 |
| 8 Conclusion | 0.2 | 总结 + future work |
| References | 0.8 | 25–35 篇 |
| **Total** | **9.9** | 需压缩到 ≤10；References 可紧凑排版 |

### 12.2 Rubric mapping

| Rubric | 权重 | 本设计的对应位置 | 关键动作 |
|---|---|---|---|
| Literature survey | 20% | §2 + Related Work | 按 4 条线组织；引用经典 + 2010s 后的加速/重启/ADMM 线性收敛；指出“缺少统一协议下跨算法族比较”的 gap |
| Problem formulation | 20% | §3 | 测量模型、Lasso/BPDN、KKT、RIP、相变、图像实例；公式编号清晰 |
| Proposed algorithms | 20% | §4 | 7 类 baseline + SAR-FISTA；复杂度表；收敛假设表；诚实说明新颖性边界 |
| Experimental analysis | 30% | §6–7 | 收敛率、相变、稳定性、条件数、scaling、消融、统计检验、可视化 |
| Code reproducibility | 10% | §11 + README | one-command、pinned、tests、CSV、GitHub |

### 12.3 Writing order（建议）

1. **Methods + Setup**（最容易，先写，锁定符号）。
2. **Results**（边跑边写；先放图，再写观察）。
3. **Introduction + Related Work**（最后写，确保与结果呼应）。
4. **Abstract + Conclusion**（最后 30 min）。
5. **压缩页数**：把大表放附录/代码链接；图合并 panel；Related Work 用 taxonomy 段落而非逐篇罗列。

### 12.4 报告中的“诚实性”段落

建议在 Discussion 明确写：

- 本实验的 $n\le16{,}384$、$m\le4{,}096$，属于中等规模；结论不外推到大规模 MRI/CT。
- 固定 DCT/wavelet 基不是 SOTA 图像先验；PSNR 低不代表算法差，算法比较才是重点。
- OMP 在相变中使用了 oracle $k$；这是有利信息，结论需相应限定。
- SAR-FISTA 的组合组件均来自文献；贡献是组合、系统消融与实证，不是新的 worst-case 定理。
- CPU-only、单机；未做多卡/分布式。

---

## 13. References（核心文献，报告可扩到 30–35 篇）

### Compressed sensing / sparse recovery

1. Candès, E. J., Romberg, J., & Tao, T. (2006). Robust uncertainty principles: Exact signal reconstruction from highly incomplete frequency information. *IEEE Transactions on Information Theory*, 52(2), 489–509.
2. Candès, E. J., & Tao, T. (2005). Decoding by linear programming. *IEEE Transactions on Information Theory*, 51(12), 4203–4215.
3. Donoho, D. L. (2006). Compressed sensing. *IEEE Transactions on Information Theory*, 52(4), 1289–1306.
4. Donoho, D. L., & Tanner, J. (2005). Neighborliness of randomly projected simplices in high dimensions. *PNAS*, 102(27), 9452–9457.
5. Donoho, D. L., & Tanner, J. (2009). Observed universality of phase transitions in high-dimensional geometry, with implications for modern data analysis and signal processing. *Philosophical Transactions of the Royal Society A*, 367(1906), 4273–4293.
6. Baraniuk, R. G. (2007). Compressive sensing. *IEEE Signal Processing Magazine*, 24(4), 118–121.
7. Foucart, S., & Rauhut, H. (2013). *A Mathematical Introduction to Compressive Sensing*. Birkhäuser.
8. Elad, M. (2010). *Sparse and Redundant Representations: From Theory to Applications in Signal and Image Processing*. Springer.
9. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267–288.
10. Chen, S. S., Donoho, D. L., & Saunders, M. A. (1998). Atomic decomposition by basis pursuit. *SIAM Journal on Scientific Computing*, 20(1), 33–61.
11. Lustig, M., Donoho, D., & Pauly, J. M. (2007). Sparse MRI: The application of compressed sensing for rapid MR imaging. *Magnetic Resonance in Medicine*, 58(6), 1182–1195.
12. Bickel, P. J., Ritov, Y., & Tsybakov, A. B. (2009). Simultaneous analysis of lasso and Dantzig selector. *Annals of Statistics*, 37(4), 1705–1732.
13. Negahban, S. N., Ravikumar, P., Wainwright, M. J., & Yu, B. (2012). A unified framework for high-dimensional analysis of M-estimators with decomposable regularizers. *Statistical Science*, 27(4), 538–557.

### Proximal / first-order algorithms

14. Daubechies, I., Defrise, M., & De Mol, C. (2004). An iterative thresholding algorithm for linear inverse problems with a sparsity constraint. *Communications on Pure and Applied Mathematics*, 57(11), 1413–1457.
15. Beck, A., & Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM Journal on Imaging Sciences*, 2(1), 183–202.
16. Nesterov, Y. (2013). Gradient methods for minimizing composite functions. *Mathematical Programming*, 140(1), 125–161.
17. Combettes, P. L., & Wajs, V. R. (2005). Signal recovery by proximal forward-backward splitting. *Multiscale Modeling & Simulation*, 4(4), 1168–1200.
18. Parikh, N., & Boyd, S. (2014). Proximal algorithms. *Foundations and Trends in Optimization*, 1(3), 127–239.
19. Beck, A. (2017). *First-Order Methods in Optimization*. SIAM.
20. O'Donoghue, B., & Candès, E. (2015). Adaptive restart for accelerated gradient schemes. *Foundations of Computational Mathematics*, 15(3), 715–732.
21. Scheinberg, K., Goldfarb, D., & Bai, X. (2014). Fast first-order methods for composite convex optimization with backtracking. *Foundations of Computational Mathematics*, 14(3), 389–417.
22. Barzilai, J., & Borwein, J. M. (1988). Two-point step size gradient methods. *IMA Journal of Numerical Analysis*, 8(1), 141–148.

### Splitting / ADMM / primal-dual

23. Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). Distributed optimization and statistical learning via the alternating direction method of multipliers. *Foundations and Trends in Machine Learning*, 3(1), 1–122.
24. Eckstein, J., & Bertsekas, D. P. (1992). On the Douglas–Rachford splitting method and the proximal point algorithm for maximal monotone operators. *Mathematical Programming*, 55, 293–318.
25. He, B., & Yuan, X. (2012). On the O(1/n) convergence rate of the Douglas–Rachford alternating direction method. *SIAM Journal on Numerical Analysis*, 50(2), 700–709.
26. Deng, W., & Yin, W. (2016). On the global and linear convergence of the generalized alternating direction method of multipliers. *Journal of Scientific Computing*, 66(3), 889–916.
27. Chambolle, A., & Pock, T. (2011). A first-order primal-dual algorithm for convex problems with applications to imaging. *Journal of Mathematical Imaging and Vision*, 40(1), 120–145.
28. Goldstein, T., & Osher, S. (2009). The split Bregman method for L1-regularized problems. *SIAM Journal on Imaging Sciences*, 2(2), 323–343.

### Coordinate descent / greedy / homotopy

29. Friedman, J., Hastie, T., & Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software*, 33(1), 1–22.
30. Tseng, P. (2001). Convergence of a block coordinate descent method for nondifferentiable minimization. *Journal of Optimization Theory and Applications*, 109(3), 475–494.
31. Pati, Y. C., Rezaiifar, R., & Krishnaprasad, P. S. (1993). Orthogonal matching pursuit: Recursive function approximation with applications to wavelet decomposition. *Proc. 27th Asilomar Conference on Signals, Systems and Computers*.
32. Tropp, J. A. (2004). Greed is good: Algorithmic results for sparse approximation. *IEEE Transactions on Information Theory*, 50(10), 2231–2242.
33. Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least angle regression. *Annals of Statistics*, 32(2), 407–499.
34. Xiao, L., & Zhang, T. (2013). A proximal-gradient homotopy method for the sparse least-squares problem. *SIAM Journal on Optimization*, 23(2), 1062–1091.
35. Agarwal, A., Negahban, S., & Wainwright, M. J. (2012). Fast global convergence of gradient methods for high-dimensional statistical recovery. *Annals of Statistics*, 40(5), 2452–2482.

### Imaging / software

36. Donoho, D. L., & Johnstone, I. M. (1994). Ideal spatial adaptation by wavelet shrinkage. *Biometrika*, 81(3), 425–455.
37. Mallat, S. (2009). *A Wavelet Tour of Signal Processing: The Sparse Way* (3rd ed.). Academic Press.
38. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612.
39. van der Walt, S., et al. (2014). scikit-image: Image processing in Python. *PeerJ*, 2, e453.
40. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
41. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272.
42. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
43. Lee, G. R., Gommers, R., Waselewski, F., Wohlfahrt, K., & O'Leary, A. (2019). PyWavelets: A Python package for wavelet analysis. *Journal of Open Source Software*, 4(36), 1237.
44. SAMPL / AT&T Laboratories Cambridge. The Olivetti Research Laboratory faces database (via scikit-learn).

> 注：报告 References 需按 NeurIPS 2025 格式核对卷期/页码；上表是设计与写作的种子列表，最终以出版社信息为准。

---

## Appendix A — English title and abstract draft

**Title:** Proximal Splitting Algorithms for Sparse Recovery: Convergence, Phase Transitions, and a Restarted FISTA Variant

**Abstract draft (numbers to fill after experiments):**

> Recovering a sparse signal from an underdetermined linear system is a canonical convex optimization problem at the heart of compressed sensing. Existing studies usually evaluate one algorithm family on its own benchmarks, so the relative behavior of proximal-gradient, splitting, primal–dual, coordinate, and greedy methods under a common protocol remains unclear. We benchmark seven solver families—ISTA, FISTA, restarted FISTA, ADMM, PDHG, coordinate descent, and orthogonal matching pursuit—on a single Lasso formulation, using synthetic sparse vectors and public Olivetti-face and natural-image data. We further propose SAR-FISTA, which combines safeguarded Barzilai–Borwein steps, adaptive restart, and $\lambda$-continuation; support debiasing is evaluated as a post-processing step for every method. Experiments characterize (i) empirical convergence rates and time-to-tolerance, (ii) phase-transition boundaries in the measurement-rate/sparsity plane, (iii) stability under noise, regularization, and conditioning, (iv) computational scaling, and (v) the contribution of each SAR-FISTA component. [Key quantitative findings.] Our results show that [finding 1], [finding 2], and [finding 3]. Code and configurations are available at [GitHub link].

**Contributions bullets（报告 Introduction 用）：**

- A unified, reproducible benchmark of seven solver families on the same Lasso instances, with matched seeds, tuning budgets, stopping rules, and KKT certificates.
- SAR-FISTA, a practical accelerated proximal-gradient variant combining safeguarded BB steps, adaptive restart, and continuation; an ablation isolates each component.
- A phase-transition and stability study that separates statistical solution quality from computational efficiency, including noise, $\lambda$, and condition-number sweeps.
- Real-image experiments on public data comparing DCT vs wavelet sparsity and Gaussian vs partial-DCT sensing, with PSNR/SSIM and runtime.
- A support-churn analysis linking estimated-support stability to convergence and debiasing gains.

---

## Appendix B — Config template

```json
{
  "seed": 20261128,
  "threads": 32,
  "paths": {
    "data": "data",
    "raw": "results/raw",
    "figures": "results/figures",
    "tables": "results/tables"
  },
  "synthetic": {
    "n": 1024,
    "m": 512,
    "k": 50,
    "noise_rel": 0.0,
    "lambda_frac": 1e-4,
    "seeds": [0, 1, 2, 3, 4],
    "max_iter": {
      "ista": 20000,
      "fista": 5000,
      "fista_restart": 5000,
      "sar_fista": 5000,
      "admm": 5000,
      "pdhg": 10000,
      "cd": 2000,
      "omp": 50
    }
  },
  "phase_transition": {
    "n": 256,
    "delta_grid": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "rho_grid": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
    "seeds": 5,
    "lambda_frac": 1e-4
  },
  "images": {
    "olivetti": {
      "size": 64,
      "validation": 20,
      "test": 100,
      "rates": [0.1, 0.25, 0.5],
      "mask_seeds": [0, 1, 2],
      "basis": "db4",
      "level": 4
    },
    "natural": {
      "size": 128,
      "patches_per_image": 5,
      "rates": [0.25, 0.5],
      "basis": "db4",
      "level": 4
    }
  },
  "solvers": {
    "ista_step": "1/L",
    "admm_rho_grid": [0.01, 0.1, 1.0, 10.0],
    "pdhg_tau_sigma": "0.99/sqrt(L)",
    "sar": {
      "bb_clip": [0.001, 1000.0],
      "backtracking_max": 20,
      "continuation_steps": 8,
      "debias_tau": 1e-4,
      "debias_solver": "lsqr"
    }
  },
  "stopping": {
    "kkt_tol": 1e-4,
    "objective_gap_tol": 1e-8,
    "time_cap_sec": 300
  }
}
```

> 注：JSON 中的键名仅为示例；实现时统一为 snake_case。

---

## Appendix C — Local feasibility measurements（2026-11-28, single run, non-final）

| 项目 | 测量值 | 说明 |
|---|---|---|
| Olivetti Faces 下载 | 2.8 s | 400×64×64, 1.4 MB，scikit-learn |
| 2D DCT 128×128（100 次） | 0.008 s | `scipy.fft.dctn`, ortho |
| Dense $512\times1024$ matvec（1,000 次） | 0.071 s | NumPy BLAS |
| $1024\times1024$ matmul（10 次） | 0.123 s | 约 175 GFLOPS |
| FISTA $n=256,m=128$, 500 iter | 23 ms | smoke test |
| ISTA 同上 | 19 ms | smoke test |
| ADMM 同上 | 35 ms | 预分解 |
| 64×64 camera, Gaussian+DCT, 25% | ~21.6 dB | 600 FISTA iter，单 seed；仅作 PSNR 量级校准 |
| 64×64 camera, Gaussian+DCT, 50% | ~26.1 dB | 同上 |

**结论**：全部 P0/P1 实验在 CPU 上约 3–4 h（含调试余量）；无需 GPU。真实图像 PSNR 在 low-20s dB（25%）是固定基 + 低采样率的正常量级，不应与 SOTA 深度先验方法比较。最终数字以正式实验为准。

---

## Appendix D — Implementation gotchas（务必先读）

1. **不要把“系数掩码”当作压缩感知**：若 $\Phi$ 是 DCT 掩码且 $\Psi$ 也是 DCT，$A=\Phi\Psi^\top$ 退化为掩码，未采样系数全丢，PSNR 只有 ~5 dB。统一用 $A=\Phi\Psi^\top$，且 $\Phi\ne\Psi$ 的采样域。
2. **先做 adjoint test**：`abs(<Ax,y> - <x,ATy>) / (||Ax|| ||y||) < 1e-10`。所有 operator（Gaussian、DCT、wavelet、mask）都要测。
3. **$L$ 估计**：power iteration；FISTA 步长必须 $\le1/L$。若用 BB 步长，backtracking 是安全网，不可省。
4. **$\lambda$ 的尺度**：始终用 $\lambda=\rho\lambda_{\max}$，不要用绝对 $\lambda$；不同 $A,y$ 的 $\lambda_{\max}$ 差几个数量级。
5. **DC/均值**：wavelet/DCT 的近似子带可能被 $\ell_1$ 收缩，导致整体亮度偏差；debiasing 可修正。若 PSNR 异常低，先检查是否只重建了 AC、DC 是否被过度惩罚。
6. **ADMM 内存**：$n=4096$ 的 $(A^\top A+\rho I)$ 是 134 MB（float64），Cholesky 可接受；$n=16{,}384$ 是 2.1 GB，不要构造。用 CG 或跳过。
7. **CD 只用于 dense**：transform operator 没有列访问；若强行 CD，每次 coordinate update 要 $O(n\log n)$，不可行。
8. **OMP 的 oracle**：相变给 $k$；报告必须标注。噪声实验用 $\|r\|\le\sigma\sqrt m$ 停止，并报告对 $\sigma$ 估计的敏感性。
9. **计时**：先 warm-up；BLAS 线程数固定；per-iteration 取 median；长实验记录 wall-clock。Windows 上 `time.perf_counter` 足够。
10. **编码/路径**：`pathlib.Path`；matplotlib `Agg` backend；中文不要出现在 CSV/图标题（报告英文）；`PYTHONIOENCODING=utf-8`。
11. **数值**：float64；若用 partial Fourier 则 complex128，内积取 real；DCT/wavelet 保持 real。
12. **debiasing 欠定**：$|\hat S|>m$ 时 LSQR 给最小范数解；在 CSV 记录 `debias_status`，不要静默。
13. **相变慢**：先粗网格（5×6×3 seeds）看趋势，再在边界附近加密；不要一上来 9×10×5×8 全跑。
14. **结果落盘**：每个 run 立即写 CSV；不要在 notebook 内存里攒着；崩溃可恢复。
15. **早提交**：29 日 22:00 前上传第一版；之后覆盖提交。不要赌 23:59 的 Canvas。
16. **内存测量**：tracemalloc 不追踪 numpy 数据缓冲区（numpy 走 malloc）；ADMM 的 134 MB Cholesky 因子在 tracemalloc 里不可见。用 psutil RSS（已装 psutil 5.9.0）或解析式记账。
17. **线程控制**：本机 numpy 是 MKL（mkl-sdl 2023.1）；线程实验必须设 `MKL_NUM_THREADS`（只设 OMP/OPENBLAS 无效）。
18. **support 判据**：统一用阈值化 support $\lvert x_j\rvert>10^{-8}\max(\|x\|_\infty,\epsilon)$ 计算 F1/churn/success；literal $x_j\ne0$ 会被小 λ 下 soft-thresholding 残留的 ~$10^{-20}$ 系数污染。
19. **BB 一致性**：SAR 的 BB 曲率必须用同序列点差（$y_k-y_{k-1}$ 与 $g_k-g_{k-1}$，都在外推点）；混用 $x$ 差与 $y$ 梯度是错的。
20. **CSV**：每次 run 记录 `stop_reason`（kkt/gap/max_iter/time_cap/failed）；ADMM/PDHG 的 KKT 每 10 iter 查一次省 rmatvec；`status` 记录失败（NaN/Inf/目标爆炸）而非静默丢弃。

---

## Appendix E — Submission checklist

- [ ] 报告 PDF ≤10 页（含图/表；按作业要求），NeurIPS 2025 模板。
- [ ] 开头有姓名 + 学号；文件名 `Name+StudentID.pdf`。
- [ ] PDF <20 MB；图矢量/300 dpi；字体嵌入。
- [ ] Abstract 含代码链接（GitHub）或脚注。
- [ ] 所有图/表可由 `make_figures.py` 从 `results/raw` 复现。
- [ ] README 一键命令；`requirements.txt` 固定版本；环境说明。
- [ ] E1 单元测试通过；adjoint/perfect reconstruction/与 sklearn 对比。
- [ ] 报告明确写出与 Group 1 的区别（§0.2 内容）。
- [ ] Limitations 段落诚实（规模、固定基、OMP oracle、CPU-only、SAR 组合性质）。
- [ ] 参考文献格式统一；无抄袭；代码/数据引用合规。
- [ ] Canvas → Assignments/Individual Assignment；提交后重新下载确认。
- [ ] 本地保留 PDF + 代码 zip 备份；29 日 22:00 前完成首交。

---

*End of design document.*
