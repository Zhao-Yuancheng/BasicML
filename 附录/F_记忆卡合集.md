# 附录 F 记忆卡合集

> 用途：把第 1–13 章的章首记忆卡集中到一处，供考前最后几轮快速回看。  
> 用法：先按章过一遍，看到卡壳的条目回对应章节 N.2–N.3 补细节；考前最后一遍只看本附录与附录 B。  
> 范围：第 1–12 章为考试范围（第 4–6 章选学不考）；第 13 章不专门考，收入备查。

## 使用说明

（1）每张记忆卡与对应章节的 `N.0 记忆卡` 逐字一致，公式写法保持原样。

（2）卡片中的（1）（2）（3）为并列要点，先背加粗关键词，再背公式与口诀。

（3）卡片只给结论与易错点，推导步骤见附录 B，模型选择见附录 C，预处理见附录 D。

（4）模拟练习用附录 E：每章一份卷，按名词解释、问答、选择、判断、公式推导五类作答，做完再对答案。

## 第1章 人工智能基础

（1）**包含关系**：AI ⊃ ML ⊃ DL；机器学习三要素＝表示（Representation）、评估（Evaluation）、优化（Optimization）。  
（2）**AI 六阶段**：起步（1956 达特茅斯会议）→ 反思 → 应用 → 低迷 → 稳步 → 蓬勃发展；高潮与“寒冬”交替。  
（3）**五种学习范式**：监督（带标签；回归连续值 / 分类离散标签）、无监督（无标签；聚类/降维/生成）、半监督（少量标记＋大量未标记）、自监督（pretext 自动生成监督信息；上下文/时序/对比；预训练—微调）、迁移（把已训练参数迁到新模型，是思想不是特定算法）。  
（4）**监督学习七步**：数据与标签 → 数据增强 → 特征工程 → 模型与损失函数 → 训练 → 验证与模型选择 → 测试及应用。  
（5）**数据划分**：训练/验证/测试常取 70%～80% / 10%～15% / 10%～15%；方法有简单随机、分层随机、时间序列划分；验证集调参，测试集只用于最终评估，不能参与调参或特征选择。  
（6）**过拟合/欠拟合**：过拟合＝训练好、测试差（高方差、模型太复杂、记住噪声）；欠拟合＝训练和测试都差（高偏差、模型太简单）。缓解：更多数据、合适复杂度、特征工程、L1/L2 正则化。  
（7）**交叉验证**：留出法；k 折（k−1 份训练、1 份验证，重复 k 次取平均）；留一法（k=m，每次只留 1 个样本）。  
（8）**回归指标**：MAE（L1，鲁棒、零点不可微）；MBE（查系统偏差方向，正负会抵消）；MAPE（百分比，实际值为 0 失效）；MSE（L2，重罚大误差、怕异常值）；RMSE（与 y 同量纲）；$R^2=1-\displaystyle\frac{SSE}{SST}$（越接近 1 越好）；调整 $R^2$ 惩罚自变量个数 k。  
（9）**分类指标**：混淆矩阵 TP/FP/FN/TN；$\mathrm{Accuracy}=\displaystyle\frac{TP+TN}{N}$（类别不平衡时会误导）；$\mathrm{Precision}=\displaystyle\frac{TP}{TP+FP}$；$\mathrm{Recall}=\displaystyle\frac{TP}{TP+FN}$；$F_1=\displaystyle\frac{2PR}{P+R}$；$\mathrm{Specificity}=\displaystyle\frac{TN}{TN+FP}$；ROC 横轴 FPR、纵轴 TPR；AUC∈[0.5,1]，越大越好。  
（10）**评价三层（PPT 补充）**：连续值（RMSE/MAE/R²）→ 概率（Brier/Log Loss/可靠性图）→ 决策（召回/精确/PR-AUC/混淆矩阵）；三层不能互相替代；结论＝指标＋验证范围＋限制条件。  
（11）**易错**：①验证集≠测试集；②R² 不是准确率，测试集上可为负；③MAE/MSE/RMSE 与 y 同量纲，MSE 是平方量纲；④Accuracy 在不平衡数据虚高；⑤稀疏事件 PR-AUC 比 ROC-AUC 更敏感，两个都要报；⑥时间序列不能随机划分；⑦缩放器、插补器只能在训练集拟合。

## 第2章 数据特征工程

（1）**特征工程**：把原始数据转化为更能表达问题本质特征的过程；简言之，发现对因变量 $y$ 有显著影响的自变量 $x$（特征）；核心问题是如何充分利用数据进行预测建模（p.29）。  
（2）**两大组成**：特征获取＝提取（时序/空间/图像）＋构造（时间/空间/统计/组合）＋生成（函数变换、归一化、离散化、属性构造、PCA）；特征选择＝过滤（Pearson/Spearman）、包裹（RFE）、嵌入（Lasso、决策树）、重要性（随机森林）（p.35–38）。  
（3）**数据类型**：结构化（关系数据库、明确行列、SQL 查询）vs 非结构化（非关系数据库、NoSQL；卫星影像、雷达图像、传感器数据）；定性（天气状况、风向，不能数值运算）vs 定量（温度、降水、风速）；气象非结构化数据占 80% 以上、年增 55%–65%（p.29–30）。  
（4）**四个数据等级**：名义级（无顺序：城市、天气现象、云分类、风向）→ 顺序级（有顺序、间隔不均：风力等级、空气质量等级、降水强度）→ 区间级（等距有序、无绝对零点：温度、气压）→ 比率级（等距有序、有绝对零点：长度、重量、湿度百分比、降水量）（p.30–31）。  
（5）**数据清洗三件事＋缺失值**：缺失值处理、标准化、归一化（p.31–32）；识别用 `isnull().sum()`，处理＝删除或 `fillna` 填充；删除看任务容忍度，填充看缺失值自身含义（p.32–33）。  
（6）**Z-Score 标准化（式2.1）**：$x_{\text{new}}=\displaystyle\frac{x-\mu}{\sigma}$；处理后均值 0、标准差 1；保留异常值信息；加快梯度下降与收敛、消除量级和量纲影响（p.33）。  
（7）**Min-Max 归一化（式2.2）**：$x_{\text{new}}=\displaystyle\frac{x-x_{\min}}{x_{\max}-x_{\min}}$，映射到 $[0,1]$；适用数值较集中；$x_{\max}$、$x_{\min}$ 不稳定则结果不稳定；新数据加入需重新定义（p.34）。  
（8）**编码**：One-Hot＝二进制向量（A$[1,0,0]$、B$[0,1,0]$、C$[0,0,1]$）；标签编码＝映射为整数，通常用于有序分类；NLP＝关键词、词频（p.34–35）。  
（9）**易错**：①标准化≠归一化；②标准化只保证均值 0、标准差 1，不改变分布形状；③Min-Max 怕极值、新样本可越界；④缩放器/插补器/编码器/特征选择只在训练集拟合；⑤LabelEncoder 给名义变量强加顺序；⑥缺测≠0；⑦标准化保留异常值信息，归一化不能保证；⑧PCA 属特征生成/降维，不是特征选择；⑨温度是区间级、降水量是比率级、风向是名义级、风力等级是顺序级；⑩树模型不需要标准化，距离/梯度/正则化模型必须标准化。

## 第3章 数据降维技术

（1）**维度灾难**：维度增加→分析/模型复杂度急剧上升、计算与可视化困难、易过拟合；三表现＝高维稀疏、欧氏距离趋于相等、维持密度需指数级样本；主因是特征多重共线性带来的冗余（p.39）。  
（2）**降维两类**：特征选择（删冗余/不相关变量）＋特征提取（合并原特征生成新特征）；七点重要性＝降复杂度、去冗余、可视化、提性能、提特征、去噪、增解释性（p.40）。  
（3）**PCA**：无监督线性；$\mathrm{PCA}(X)=XW$（式3.1）；五步＝列标准化→$C=\displaystyle\frac{1}{m}XX^{\mathrm{T}}$（此处按教材式(3.1) 取向记 XXᵀ；正文 3.3.1 按行＝样本、列＝变量写作 XᵀX，二者互为转置）→特征分解→按特征值降序取前 k 个特征向量→$Z=PX$（等价 $Z=XW$）；**特征向量＝方向，特征值＝该主成分方差**。  
（4）**PCA 推导一句话**：$\max_w w^{\mathrm{T}}Cw$，s.t. $w^{\mathrm{T}}w=1$ → 拉格朗日求导得 $Cw=\lambda w$；目标值＝$\lambda$，取最大特征值对应特征向量。  
（5）**EOF**：气象要素场上的 PCA；$X$ 行＝时间点、列＝空间点；先距平，再乘 $\displaystyle\sqrt{\cos\phi}$ 加权（实验4）；空间函数（空间模态，不随时间变）＋时间函数（主分量，空间点线性组合），两者正交；方差贡献率之和＝1，累计达 80% 可用前几个代表主要特征；**EOF 只是统计方法，结果本身无物理意义**（p.42）。  
（6）**SVD**：$A=U\Sigma V^{\mathrm{T}}$（3.2）；$UU^{\mathrm{T}}=I$（3.3）、$VV^{\mathrm{T}}=I$（3.4）；$\Sigma=\mathrm{diag}(\sigma_1,\ldots,\sigma_p)$，$\sigma_1\ge\cdots\ge\sigma_p\ge0$（3.5）；保留大奇异值降维去噪。  
（7）**SVD 与 PCA**：$X=U\Sigma V^{\mathrm{T}}$ ⇒ $X^{\mathrm{T}}X=V\Sigma^2V^{\mathrm{T}}$；右奇异向量＝主成分方向，$\sigma_i^2/(m-1)$＝特征值，得分 $=U_k\Sigma_k=XV_k$，低秩重构 $X_k=U_k\Sigma_kV_k^{\mathrm{T}}$。  
（8）**NMF**：$V_{m\times n}\approx W_{m\times r}H_{r\times n}$（3.6），$V,W,H\ge0$；W 基矩阵（局部部件）、H 系数/权重矩阵；Lee & Seung 1999。  
（9）**t-SNE**：高斯条件概率 $p_{j\mid i}$（3.7）→联合概率 $p_{ij}$（3.9）→低维 t 分布 $q_{ij}$（3.11）→KL 损失 $C=\displaystyle\sum_i\displaystyle\sum_j p_{ij}\log\displaystyle\frac{p_{ij}}{q_{ij}}$（3.12）→梯度（3.13）→动量更新（3.14）；七步；用于 2/3 维可视化。  
（10）**LDA**：有监督线性；最大化类间散度、最小化类内散度；求 $S_W^{-1}S_B$ 的特征值/特征向量，取前 k 个；投影维数 ≤ 类别数−1。  
（11）**ICA**：$X_{n\times m}=A_{n\times n}S_{n\times m}$（3.15）；中心化→白化（借 PCA 使各维不相关、方差 1）→FastICA 最大化非高斯性；源信号统计独立、非高斯。  
（12）**KernelPCA**：核函数把数据隐式映到高维特征空间，再在特征空间做 PCA；六步；rbf 核；适合非线性结构。  
（13）**易错**：①主成分是原变量的线性组合，不是挑出来的原变量；②特征值＝方差、特征向量＝方向，别写反；③EOF 结果无物理意义，要结合专业知识解释；④多要素不标准化会被大量纲变量主导；格点场逐列标准化又会抹平区域方差；⑤格点场不加权会夸大高纬小面积格点；⑥$\displaystyle\sqrt{\cos\phi}$ 乘在数据上，平方量才按 $\cos\phi$ 加权；⑦t-SNE 图上的距离/簇大小不能定量读、不能变换新样本；⑧LDA 要标签、维数受限、线性；⑨ICA 要求独立非高斯；⑩PCA/EOF 的符号与次序不唯一，对照真值要先 |r| 匹配＋符号对齐；⑪方差贡献率高≠重构误差小≠物理上最重要。

## 第4章 进化算法（选学·不考，供参考）

（1）**一句话立论**：把待求解问题的初始解映射为“染色体”，用适应度函数给每个候选解打分，让高分个体以更大概率繁殖，经选择、交叉、变异逐代进化为最优解（⌈教材 p.56⌋）。  
（2）**四种技术**：GA 线性/二进制染色体；ES 实数编码＋高斯变异；DE 实数编码＋差分变异；GP 树形编码、自动生成程序或公式。  
（3）**GA 六过程**：初始化种群 → 个体评价 → 选择运算 → 交叉运算 → 变异运算 → 终止条件判断（p.56）；流程四步见教材 p.59 图4.5。  
（4）**适应度**：默认最大化；求最小取反（×−1）；轮盘赌要求适应度非负（p.57–58）。  
（5）**三算子**：选择＝按适应度分配繁殖机会（低适应度仍小概率保留）；交叉＝互换双亲部分染色体；变异＝以极低概率随机改变一个或多个基因（p.57–58）。  
（6）**图式定理**：阶＝固定数字数；定义长度＝最远两个固定数字距离；低阶、定义长度短、适应度高于平均的图式指数增长（p.58）。  
（7）**ES**：变异 $\tilde x_k=x_k+\varepsilon_k$，$\varepsilon_k\sim N(0,\sigma^2)$，$\sigma^2$ 即变异程度，先大后小；（μ+λ）从父代＋子代取 μ，（μ，λ）只从子代取 μ 且 $\lambda>\mu$（p.60–61）。  
（8）**DE 三式**：变异 $u_i=x_{r1}+F\times(x_{r2}-x_{r3})$（4.1）；交叉逐分量 $rand\le CR$ 取 $u_{i,j}$、否则取 $x_{i,j}$（4.2）；选择 $f(v_i)\le f(x_i)$ 取 $v_i$、否则留 $x_i$（4.3）（p.63）。  
（9）**GP**：叶节点＝终止符，内部节点＝函数（基元）；轮盘赌 $P_i=\displaystyle\frac{f_i}{\sum_{k=1}^{N}f_k}$；初始化三法＝完全法 / 生长法 / 倾斜对半法（最常用）（p.66）。  
（10）**易错**：①随机搜索不保证全局最优；②适应度是自定义目标函数，不是准确率；③DE 的 F、CR 与 GA 的 Pc、Pm 不是一回事；④教材 4.4.2 实践是实数编码 GA 框架，不是树形 GP；⑤收敛曲线变平可能是早熟，不是全局最优；⑥结果随种子变化，要多次运行。

## 第5章 群体智能算法（选学·不考，供参考）

（1）**群体智能（SIA）**：模仿动物群体行为求解复杂优化问题；核心＝无集中控制、个体简单互动、群体涌现求解能力（p.68）。五种：ACO（1992）、PSO（1995）、BA（2006）、FA（2008）、GWO（2014）。  
（2）**ACO**：$P_{ij}=\displaystyle\frac{\tau_{ij}^{\alpha}\eta_{ij}^{\beta}}{\displaystyle\sum_{k\in N}\tau_{ik}^{\alpha}\eta_{ik}^{\beta}}$（5.1）；$\tau_{ij}(t+1)=(1-\rho)\tau_{ij}(t)+\Delta\tau_{ij}$（5.2）；$\Delta\tau_{ij}=Q/L$（仅最优路径）或 0（5.3）；$\eta=1/d$；α 信息素、β 启发式、ρ 挥发、Q 增量、L 最短路径。  
（3）**PSO**：$v_i(t+1)=wv_i(t)+c_1r_1(pBest_i-p_i(t))+c_2r_2(gBest-p_i(t))$（5.4）；$p_i(t+1)=p_i(t)+v_i(t+1)$（5.5）；惯性 w、认知 c1、社会 c2，常取 2 左右；w 随迭代递减；限最大速度。  
（4）**BA**：雇佣蜂（开发已知源）/观察蜂（按信息跟随）/侦查蜂（随机搜新源）；$x_i^{new}=x_i+\phi_i(x_i-x_j)$，$\phi_i\in[-1,1]$（5.6）；$\tau_i(t+1)=(1-\rho)\tau_i(t)+\Delta\tau_i$（5.7）；$P_i=\displaystyle\frac{\tau_i^{\alpha}}{\displaystyle\sum_{k=1}^{n}\tau_k^{\alpha}}$（5.8，无 η）。  
（5）**FA**：亮度＝目标函数值的负值；吸引力随距离按 $e^{-\gamma r^2}$ 衰减；$x_i(t+1)=x_i(t)+\beta_0e^{-\gamma r^2}(x_j-x_i)+\alpha(rand()-0.5)$（5.9）＝吸引项＋随机项。  
（6）**GWO**：α 首领、β 次领、δ 第三、普通狼跟随；$D_i=C\lvert X_\alpha-X_i\rvert$（5.10）；$X_i^{new}=X_\alpha-AD_i$（5.11）；正文 A、C 为 [0,1] 随机数（代码 A=2rand−1、C=2rand，卷面以正文为准）；实践对三领导取平均。  
（7）**统一框架**：目标函数（适应度）＋搜索空间 [lo,hi]＋种群规模×迭代次数；教材 5.6 示例 $f(\theta)=\displaystyle\sum_{j}(\theta_j-50)^2$、search_space=[0,100]、n_iterations=100。  
（8）**评价**：最优适应度（最好一次）＋收敛曲线（怎么找到的）＋多次运行稳定性（可复现吗）＋运行时间/目标函数调用次数（代价）；单次最优值不可作结论。  
（9）**易错**：①ACO 离散图，PSO/BA/FA/GWO 连续；②α 一号多义（ACO/BA 幂指数、FA 随机因子、GWO 首领狼）；③本章 BA＝蜂群算法（Bee Algorithm），第 6 章 BA＝蝙蝠算法（Bat Algorithm）；④GWO 正文与代码 A、C 范围不一致；⑤教材实践代码为简化示意；⑥选学·不考。

## 第6章 其他自然启发算法（选学·不考，供参考）

（1）**选学·不考**：四类自然启发随机寻优——模拟退火（SA）、蝙蝠（BA）、混合蛙跳（SFLA）、鲸鱼优化（WOA）；都是“黑箱＋随机＋迭代”，不依赖梯度，不保证严格全局最优。  
（2）**搜索分类**：盲目搜索＝路线按预定策略、中间信息不改策略；启发式搜索＝利用中间信息改进搜索策略；自然启发算法靠个体信息处理与共享，使群体从无序到有序演化（p.85）。  
（3）**SA 四步**：初始解 $x_0$ → 扰动得 $x_1$ → 状态接收：$f(x_1)<f(x_0)$ 必接受，否则按 Metropolis 概率 $P=\exp\!\left(-\displaystyle\frac{f(x_1)-f(x_0)}{T}\right)$ 接受 → 达阈值输出最优解（p.85）。  
（4）**SA 温度**：高温→$P$ 大、接受劣解、广搜、跳局部最优；低温→$P$ 小、只接受改善解、精细搜索；降温 $T\leftarrow\alpha T$，$\alpha\in(0,1)$；双层循环＝外层控温＋内层马尔可夫链长度（p.86）。  
（5）**BA 公式**：$f_i=f_{\min}+(f_{\max}-f_{\min})\beta$（6.1）；$v_i^{t}=v_i^{t-1}+(x_i^{t}-X^{*})f_i$（6.2）；$x_i^{t}=x_i^{t-1}+v_i^{t}$（6.3）；局部游走 $x_{new}=x_{old}+\varepsilon A^{t}$（6.4，$\varepsilon\in[-1,1]$）（p.88）。  
（6）**BA 响度/脉冲率**：$A_i^{t+1}=\alpha A_i^{t}$（6.5）→ $t\to\infty$ 时 $A_i^t\to0$；$r_i^{t+1}=r_i^{0}(1-e^{-\gamma t})$（6.6）→ $r_i^t\to r_i^0$；只有位置得到优化后才更新（p.88–89）。  
（7）**SFLA**：最小化 $Fitness(i)=\displaystyle\frac{1}{1+f(x_i)}$（6.7），最大化 $Fitness(i)=f(x_i)$（6.8）；$N=M\times n$（6.9）；降序排序记录 $Px$，轮流分配：第 1 子群取第 1、$M+1$、$2M+1$…只（p.90）。  
（8）**SFLA 更新**：最差蛙先向局部最优跳 $x_{new}=x_{worst}+\mathrm{rand}()(x_{best}-x_{worst})$（6.10）→ 失败向全局最优跳 $x_{worst}+\mathrm{rand}()(x_{globalbest}-x_{worst})$（6.11）→ 仍失败随机生成；元进化后全部混合重排（p.90–91）。  
（9）**WOA**：$D=\lvert C\cdot X^{*}(t)-X(t)\rvert$（6.12），$C=2\cdot r$（6.13，$r\in[0,1]$）；螺旋 $X(t+1)=D\cdot e^{b\cdot l}\cdot\cos(2\pi l)+X^{*}(t)$（6.14，$b$ 形状常数、$l\in[-1,1]$）；三种行为＝环绕猎物（随机参数小）/搜索猎物（随机数大）/气泡网攻击（p.92）。  
（10）**易错**：①Metropolis 只在 $f(x_1)\ge f(x_0)$ 时用；②α 在 SA 是降温系数、在 BA 是响度衰减系数，都∈(0,1)；③BA 的 $\beta\in[0,1]$、$\varepsilon\in[-1,1]$、$\gamma>0$；④SFLA 先局部后全局再随机；⑤WOA 的 $C$ 是 $2r$ 不是 $2r-1$；⑥“最优解”＝迄今最好解，不保证全局最优；⑦选学不考，但名解与更新式可作“全局优化”答题素材。

## 第7章 线性模型

（1）**线性回归**：$Y=\beta_0+\beta_1X_1+\cdots+\beta_pX_p+\varepsilon$；$\beta_0$ 截距、$\beta_j$ 回归系数（自变量每变 1 单位，因变量平均变化量）、$\varepsilon$ 误差项。最小二乘目标：$\displaystyle\min_{\beta}\sum_{i=1}^{n}\big[y_i-(\beta_0+\beta_1x_i)\big]^2$（p.94）。  
（2）**最小二乘四条假设**：线性关系、误差项独立性、同方差性、误差项正态分布；局限：对异常值敏感、假设偏严（p.94–95）。  
（3）**OLS 闭式解**：$\hat\beta=(X^{\top}X)^{-1}X^{\top}y$（式 7.2）；$X^{\top}X$ 接近不可逆时估计不稳。  
（4）**岭回归（L2）**：$J(\beta)=\displaystyle\sum_{i=1}^{n}\Big(y_i-\beta_0-\sum_{j=1}^{p}\beta_jx_{ij}\Big)^2+\lambda\sum_{j=1}^{p}\beta_j^2$（式 7.1）；$\hat\beta_{\text{ridge}}=(X^{\top}X+\lambda I)^{-1}X^{\top}y$（式 7.3）；$\lambda=0$ 退 OLS，$\lambda\uparrow$ 系数收缩、复杂度降；先标准化（p.96–97）。  
（5）**Lasso（L1）**：式(7.4) 把平方惩罚换成 $\lambda\displaystyle\sum_{j=1}^{p}\lvert\beta_j\rvert$；$\lambda\uparrow$ 部分系数被压为 0，自动特征选择；L1 在 0 不可导 → 坐标下降/最优化方法；$\lambda$ 用交叉验证或 AIC/BIC 选（p.99）。  
（6）**逻辑回归**：$P(y=1\mid x)=\sigma(w^{\top}x+b)$，$\sigma(z)=\displaystyle\frac{1}{1+e^{-z}}$（式 7.5）；损失＝负对数似然/交叉熵 $L=-[y\log\hat y+(1-y)\log(1-\hat y)]$（式 7.6）；梯度 $\nabla_wL=(\hat y-y)x$，$\partial L/\partial b=\hat y-y$；更新 $w\leftarrow w-\eta(\hat y-y)x$（p.102）。  
（7）**Softmax 回归**：$P(y=j\mid x)=\displaystyle\frac{e^{w_j^{\top}x+b_j}}{\sum_{k=1}^{K}e^{w_k^{\top}x+b_k}}$（式 7.10）；损失 $L=-\displaystyle\sum_{j=1}^{K}y_j\log\hat y_j$（式 7.11），$y$ 为 one-hot；梯度 $\partial L/\partial w_j=(\hat y_j-y_j)x$，$\partial L/\partial b_j=\hat y_j-y_j$（p.103）。  
（8）**关系**：Softmax 是逻辑回归的推广；二分类时 Softmax 退化为 sigmoid，与逻辑回归等价；二者同属广义线性模型（GLM），都用最大似然估计（MLE）和类似优化算法（如梯度下降）（p.104）。  
（9）**损失函数**：交叉熵（式 7.7/7.8）、Hinge $\max(0,1-y_i\hat y_i)$（式 7.9，常用于 SVM）、多类交叉熵（式 7.12）、类别平衡交叉熵加 $\beta_c$（式 7.13，与类频率成反比）（p.102–104）。  
（10）**线性可分/不可分**：存在/不存在线性决策边界（直线、平面、超平面）完全分开各类；不可分对策：核技巧、非线性模型/深度学习、特征工程与数据清洗、集成学习（p.101）。  
（11）**易错**：① 教材 $\lambda$ 对应 sklearn 的 `alpha`；② 逻辑回归的 `C` 是正则强度倒数，$C$ 越小正则越强；③ OLS 预测值不因标准化改变，但系数不可比，加正则前必须标准化；④ 标准化只在训练集拟合（Pipeline 防泄漏）；⑤ 精度≠参数稳定、稀疏≠因果（实验 12）；⑥ 正则化不一定提升精度；⑦ 概率输出≠校准概率；⑧ 时间序列按时间划分，测试集只用一次。

## 第8章 决策树和集成学习

（1）**单树**：节点（根/内部/叶）＋边；分裂标准＝信息增益（ID3）、增益率（C4.5）、基尼（CART）；预测 $\hat y=\displaystyle\sum_m c_m I(x\in R_m)$；边界与坐标轴平行，不需标准化。  
（2）**熵**：$H(T)=-\displaystyle\sum_{i=1}^{K}p_i\log_2 p_i$；$IG(T,A)=H(T)-\displaystyle\sum_{v}\frac{|T_v|}{|T|}H(T_v)$（式 8.1）；增益率 $=\displaystyle\frac{IG(T,A)}{IV(A)}$（式 8.2）。  
（3）**基尼**：$Gini(T)=1-\displaystyle\sum_{i=1}^{n}p_i^2$（式 8.3）；二分类 $=2p(1-p)$；越小越纯；CART 选加权基尼最小的二元划分。  
（4）**回归树**：不纯度＝方差/MSE；叶输出＝叶内均值；准则＝方差降低；$\hat y$ 分段常数。  
（5）**剪枝**：预剪枝＝提前停止（max_depth、min_samples_split/leaf、min_impurity_decrease；省时但可能欠拟合、短视）；后剪枝＝先长满再自底向上删（ccp_alpha；更准但贵）。  
（6）**集成**：Bagging/Boosting/Stacking；基模型独立且错误率<50% → 错误率指数下降；误差＝偏差²＋方差＋噪声；Bagging 降方差、Boosting 降偏差。  
（7）**AdaBoost**：$w_i^{(1)}=\displaystyle\frac{1}{n}$（8.8）；$\varepsilon_m=\displaystyle\sum_i w_i^{(m)}I(y_i\ne G_m(x_i))$（8.9）；$\alpha_m=\displaystyle\frac{1}{2}\ln\frac{1-\varepsilon_m}{\varepsilon_m}$（8.10）；错分权重 $\times e^{\alpha_m}$（8.11）再归一化（8.12）；$H(x)=\mathrm{sign}\big(\displaystyle\sum_m\alpha_m G_m(x)\big)$（8.13）。  
（8）**GBDT**：$F_0$＝均值/对数概率；$r_i^{(m)}=y_i-F_{m-1}(x_i)$（8.14）；$F_m=F_{m-1}+\gamma_m h_m$（8.15）；推广为负梯度/伪残差。  
（9）**XGBoost**：$L=\displaystyle\sum_i l(y_i,\hat y_i)+\sum_t\Omega(f_t)$（8.16）；$\hat y_i=\displaystyle\sum_t f_t(x_i)$（8.17）；$\mathrm{Gain}=\displaystyle\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma$（8.18）；λ 压叶子权重、γ 是分裂门槛。  
（10）**LightGBM**：直方算法（分桶）＋Leaf-wise（选增益最大叶子）＋并行/分布式；控过拟合靠 num_leaves、max_depth、min_gain_to_split、早停。  
（11）**Stacking**：k 折得基学习器预测 → $Z=[y_1,y_2,y_3]$ → 元学习器 $M_{meta}:Z\to y$（8.19–8.21）。  
（12）**Bagging/RF**：Bootstrap 有放回抽 B 份、各训一棵；回归平均、分类投票；OOB≈36.8%；RF＝Bagging＋节点特征随机子集；$\mathrm{Var}(\bar f)=\rho\sigma^2+\displaystyle\frac{1-\rho}{B}\sigma^2$（PPT）。  
（13）**易错**：① 教材式(8.11) 对正确样本乘 1，归一化后与标准式等价；② 8.3 式(8.5) 无 ½、用 log，8.4.1 式(8.10) 是 ½ln；③ 树不需标准化，教材 8.1.5 先缩放只是流程演示；④ 时间序列按时间划分，随机划分高估；⑤ OOB 不是 Test；⑥ MDI 只看训练集、偏连续/高基数、相关特征分摊，不等于因果；⑦ Accuracy 不平衡虚高，看 PR-AUC/Brier/混淆矩阵；⑧ AdaBoost 对噪声敏感（负结果），GBDT 更稳；⑨ Boosting 必须早停，停止轮数是超参数；⑩ 树概率离散、极端值被叶均值拉向均值。

## 第9章 支持向量机

（1）**一句话**：SVM 找位于两类“正中间”的划分超平面，使异类支持向量之间的间隔 $\gamma$ 最大；基本型是凸二次规划，解唯一且全局最优（⌈教材 p.128、131⌋）。  
（2）**距离与间隔**：点 $x$ 到超平面距离 $r=\displaystyle\frac{g(x)}{\lVert w\rVert}$（9.6）；异类支持向量距离之和即间隔 $\gamma=\displaystyle\frac{2}{\lVert w\rVert}$（9.10）；原点到超平面距离 $\displaystyle\frac{\lvert b\rvert}{\lVert w\rVert}$。  
（3）**基本型（9.12）**：$\displaystyle\min_{w,b}\frac{1}{2}\lVert w\rVert^2\ \text{s.t.}\ y_i(w^Tx_i+b)\ge1$；由 $\displaystyle\max_{w,b}\frac{2}{\lVert w\rVert}$（9.11）等价而来。  
（4）**对偶（9.18–9.19）**：$\displaystyle\max_\alpha\sum_{i=1}^m\alpha_i-\frac{1}{2}\sum_{i=1}^m\sum_{j=1}^m\alpha_i\alpha_jy_iy_jx_i^Tx_j$，s.t. $\displaystyle\sum_{i=1}^m\alpha_i y_i=0,\ \alpha_i\ge0$；$\alpha_i>0$ 的样本是支持向量；二次规划规模正比于样本数，SMO 求解。  
（5）**核技巧**：$K(x,z)=\phi(x)\cdot\phi(z)$（p.133）；决策函数 $g(x)=\displaystyle\sum_{i=1}^m\alpha_i^*y_iK(x,x_i)+b^*$（9.24）；对称函数是核函数 $\Leftrightarrow$ 核矩阵 $K_M$ 半正定（9.25）。  
（6）**常用核（表9.1）**：线性 $x_i^Tx_j$；多项式 $(x_i^Tx_j)^d$；高斯 $\exp\!\left(-\displaystyle\frac{\lVert x_i-x_j\rVert^2}{2\sigma^2}\right)$；拉普拉斯 $\exp\!\left(-\displaystyle\frac{\lVert x_i-x_j\rVert}{\sigma}\right)$；Sigmoid $\tanh(\beta x_i^Tx_j+\theta)$。  
（7）**软间隔（9.32）**：$\displaystyle\min_{w,b}\frac{1}{2}\lVert w\rVert^2+C\sum_{i=1}^m\xi_i$，s.t. $y_i(w^Tx_i+b)\ge1-\xi_i,\ \xi_i\ge0$；hinge 损失 $\max\{0,1-z\}$（9.28）；$C$ 大严惩误分类、$C$ 小间隔大。  
（8）**SVR**：$\varepsilon$-不敏感损失（9.43）——$\lvert y_i-w^Tx_i-b\rvert\le\varepsilon$ 无损失，超出部分减 $\varepsilon$；基本型（9.44）两侧松弛 $\xi_i^+,\xi_i^-$；$(\alpha_i^--\alpha_i^+)\ne0$ 为支持向量；核化 $g(x)=\displaystyle\sum_j(\alpha_j^--\alpha_j^+)K(x,x_j)$。  
（9）**正则化视角（9.39）**：$\displaystyle\min_g\Omega(g)+C\sum_i l(g(x_i),y_i)$；$L_2$ 均衡分量，$L_0/L_1$ 产生稀疏。  
（10）**口诀**：找中间、最大化间隔＝最小化范数；支持向量是“最难分类的样本”，不是“最具代表性的样本”；标准化是模型结构的一部分；SVM 输出不是概率。  
（11）**易错**：①间隔是 $\displaystyle\frac{2}{\lVert w\rVert}$，不是 $\displaystyle\frac{1}{\lVert w\rVert}$；②对偶约束 $\displaystyle\sum\alpha_i y_i=0$ 不能丢；③$C$ 是惩罚系数不是核参数；④高斯核 $\sigma$ 大→欠拟合、小→过拟合；⑤Accuracy 在稀疏事件上虚高，看 PR-AUC；⑥随机划分会高估时空泛化。

## 第10章 朴素贝叶斯算法和 EM 算法

（1）**贝叶斯定理**：$P(A\mid B)=\displaystyle\frac{P(B\mid A)P(A)}{P(B)}$；先验 $P(A)$ × 似然 $P(B\mid A)$ ÷ 边缘 $P(B)$ = 后验 $P(A\mid B)$；划分下分母用全概率展开（式 10.2）。  
（2）**条件独立假设**：给定类别，特征两两独立 $P(X_i,X_j\mid C)=P(X_i\mid C)P(X_j\mid C)$；作用是把联合条件概率拆成连乘（式 10.6）。  
（3）**朴素贝叶斯决策**：$P(c_i\mid x)\propto P(c_i)\displaystyle\prod_{j=1}^{n}P(x^{(j)}\mid c_i)$（式 10.7）；分母 $P(x)$ 对各类相同，可略；取最大后验类（最小错误率）。  
（4）**取对数**：$\log P(c_i\mid x)=\log P(c_i)+\displaystyle\sum_{j=1}^{n}\log P(x^{(j)}\mid c_i)$（式 10.13/10.16）；连乘变求和、防下溢、argmax 不变。  
（5）**参数估计**：先验 $N_i/N$；离散 $N_{ij}/N_i$；连续按高斯密度，每类每特征估 $\mu_{ij}$、$\sigma_{ij}^2$（式 10.8–10.12）。  
（6）**拉普拉斯平滑**：$P(x^{(j)}=a\mid c_i)=\displaystyle\frac{N_{ij}+1}{N_i+\lvert A_j\rvert}$（式 10.14）；分子加 1、分母加“取值总数” $\lvert A_j\rvert$，保证概率和仍为 1、消灭 0 概率。  
（7）**EM 目标**：$\log P(X\mid\theta)=\log\displaystyle\sum_{Z}P(X,Z\mid\theta)$（式 10.18）；含隐变量求和，直接最大化困难。  
（8）**E 步**：$Q(\theta\mid\theta^{(t)})=\mathbb{E}_{Z\mid X,\theta^{(t)}}[\log P(X,Z\mid\theta)]$（式 10.19）——用当前参数算隐变量后验，再求完全数据对数似然的期望。  
（9）**M 步**：$\theta^{(t+1)}=\arg\max_{\theta}Q(\theta\mid\theta^{(t)})$（式 10.20）；交替至 $Q$ 变化小于阈值或达最大迭代次数。  
（10）**EM 性质**：对数似然单调不降；只保证局部最优；对初值、$K$ 敏感；无特征独立假设，是参数估计方法。  
（11）**联系与区别**：都依赖贝叶斯定理、都处理不确定性；NB＝生成式分类、条件独立、不迭代、输出类别概率；EM＝参数估计、无独立假设、迭代、输出参数（p.148）。  
（12）**易错**：① 分母 $P(x)$ 与类别无关才能略；② “朴素”指条件独立假设，不是算法简单；③ 零概率会让整个连乘为 0，必须平滑；④ 连续特征的高斯密度不是概率，可大于 1；⑤ NB 概率输出常过度自信，≠可靠概率；⑥ NB 不需标准化，但连续特征有分布假设；⑦ EM 似然单调升不等于全局最优；⑧ 对数似然大不等于聚类好，$K$ 要用 BIC/AIC 定。

## 第11章 K近邻算法

（1）**一句话**：KNN＝“看邻居”——算距离 → 取最近 K 个 → 分类投票 / 回归取均值；训练阶段几乎不计算，计算全部推迟到预测（惰性学习）⌈教材 p.149⌋。  
（2）**四步**：①选正整数 K → ②算距离 → ③定最近 K 个邻居 → ④分类投票（众数）、回归取均值（p.149）。  
（3）**距离**（p.150）：欧氏 $\displaystyle\sqrt{\sum_{i=1}^{n}(p_i-q_i)^2}$（式 11.2）；曼哈顿 $\displaystyle\sum_{i=1}^{n}\lvert p_i-q_i\rvert$（式 11.3）；切比雪夫 $\displaystyle\max_{i=1}^{n}\lvert p_i-q_i\rvert$（式 11.4）；闵可夫斯基 $\displaystyle\left(\sum_{i=1}^{n}\lvert p_i-q_i\rvert^{r}\right)^{1/r}$（式 11.5），r=2 欧氏、r=1 曼哈顿、r→∞ 切比雪夫。  
（4）**K 值**：$K=\displaystyle\sqrt{n}$（式 11.1，n=100→K=10）；K 折交叉验证取平均性能最优；误差曲线取开始平缓的拐点；高维可稍大 K 防过拟合（p.149–150）。  
（5）**投票**：简单多数 $y=\mathrm{mode}\{c_1,\dots,c_K\}$（式 11.6）；加权 $\displaystyle\hat y=\arg\max_{c\in C}\sum_{i=1}^{K}W_i\cdot l(c_i=c)$（式 11.7），$W_i\propto 1/d_i$；算例 A 权重 $10+3.33=13.33$、B 权重 5（p.151）。  
（6）**偏差-方差**：K 小→低偏差高方差（过拟合、怕噪声）；K 大→高偏差低方差（欠拟合、曲线被拉平）；K=n 退化为全局众数/均值 ⌈推断⌋。  
（7）**KD 树**：构建＝选方差最大（或循环）维度 → 取中位数 → 左 ≤、右 > 递归；搜索＝下行到叶 → 算距离记最近 → 回溯看“超平面到查询点距离 < 当前最近距离”才搜另一侧 → 更新；<20 维有效，高维“维度的诅咒”⌈教材 p.151–152⌋。  
（8）**工程**：KNN 完全依赖距离→必须先标准化；缺失先插补；类别特征独热；高维先降维；时间/空间分块划分；类别不平衡看召回/CSI 而非只报 Accuracy ⌈推断⌋。  
（9）**易错**：①“没有训练阶段”≠没有模型，是惰性学习；②K 折交叉验证的 K 与邻居数 K 同名不同义；③误差曲线取拐点不是最小值；④二分类 K 取偶数会平票，常取奇数；⑤量纲不统一时大数值变量主导距离；⑥教材原文“名可夫斯基距离”即闵可夫斯基距离；⑦预测值是邻域均值/众数，不是概率 ⌈推断⌋。

## 第12章 聚类算法

（1）**外部指标（要参考划分，越大越好）**：RI（12.1）、ARI（12.2）、F/F1（12.4）、Jaccard（12.5）、FM（12.6）、AMI（12.7）。  
（2）**内部指标（无参考）**：轮廓 $S=\displaystyle\frac{b-a}{\max(a,b)}$，$S\in[-1,1]$ 越近 1 越好；CH（12.9）越大越好；DBI（12.11）越小越好；DVI（12.12）越大越好。  
（3）**K-means**：目标 $J=\displaystyle\sum_{k=1}^{K}\displaystyle\sum_{x\in S_k}\lVert x-c_k\rVert_2^2$；①分配 式(12.13) 就近 → ②更新 式(12.14) $c_k=\displaystyle\frac{1}{|S_k|}\displaystyle\sum_{x\in S_k}x$（簇内均值）→ ③迭代至中心移动<阈值。口诀：就近分、均值更、交替到稳；只保证局部最优，初始中心与 K 敏感。  
（4）**层次聚类**：分裂（自顶向下）/ 凝聚（自底向上）；簇间距离：类平均 / 单链接 / 全链接。  
（5）**DBSCAN**：ε 邻域 → 核心对象（≥MinPts）→ 密度直达 → 密度可达 → 密度相连；簇＝密度相连点的最大集合；任意形状、抗噪、对 ε 与 MinPts 敏感；噪声标签 −1。  
（6）**GMM**：K 个高斯混合；三概念＝高斯分布 / 混合成分 / 混合系数；EM：E 步 Q（12.15）→ M 步 μ、σ、φ、N（12.16–12.19）；BIC/AIC 选 K；软聚类。  
（7）**SOM**：竞争 → BMU $(c_x,c_y)$ → 邻域权重 $h_{ij}$（12.21）→ 更新 $W\leftarrow W+lr\cdot h\cdot(X-W)$ → 学习率衰减 $lr(t)=\displaystyle\frac{lr_0}{1+t\lambda/2}$（12.22）；7 步；每节点一簇；先标准化。  
（8）**谱聚类**：$S\to W,D\to L\to D^{-1/2}LD^{-1/2}\to$ 最小 k1 个特征向量组成 F → 聚成 k2 类（8 步）。  
（9）**FCM**：隶属度 ∈[0,1]；质心＝隶属度加权平均；m≈2；迭代至收敛。  
（10）**K-medoids**：质心＝离均值最近的真实样本；$\min C=\displaystyle\sum_{C_i}\displaystyle\sum_{P_i\in C_i}|P_i-C_i|$（12.23）。  
（11）**Mean Shift**：$M_h(x)=\displaystyle\frac{1}{k}\displaystyle\sum_{x_i\in S_h}(x_i-x)$（12.24）；改进式加核与权重（12.26）；$|M_h(x)-x|<\varepsilon$ 时停。  
（12）**易错**：①内/外指标方向；②密度可达有方向、密度相连无方向；③噪声≠错误数据；④稳定度、归属概率≠天气预报概率；⑤梅雨锋→K-means 球形偏好错分；⑥距离/密度类必须先标准化；⑦环流场先距平，格点做纬度加权 $\displaystyle\sqrt{\cos\phi}$；⑧聚类≠降维，二维投影不能替代高维聚类；⑨轮廓/CH 偏爱球形簇，非凸簇不宜用它们下结论。

## 第13章 马尔科夫链蒙特卡罗方法（不专门考，供参考）

（1）**要解决的问题**：后验 $\pi(\theta)\propto p(y\mid\theta)p(\theta)$ 的归一化常数算不出、高维积不动；蒙特卡罗用样本均值代替积分，MCMC 用马尔科夫链的稳态分布“造”出服从 $\pi$ 的样本。  
（2）**蒙特卡罗积分（式13.4）**：$\theta=\displaystyle\int_a^b f(x)\mathrm{d}x=\displaystyle\int_a^b\displaystyle\frac{f(x)}{p(x)}p(x)\mathrm{d}x\approx\displaystyle\frac{1}{n}\displaystyle\sum_{i=0}^{n-1}\displaystyle\frac{f(x_i)}{p(x_i)}$；取 $p(x)=\displaystyle\frac{1}{b-a}$ 时退化为式(13.3)。  
（3）**接受-拒绝（13.1.2）**：选可采样的提议分布 $q(x)$ 与常数 $k$ 使 $kq(x)\ge p(x)$；抽 $z_0\sim q$、$u\sim U(0,kq(z_0))$，$u$ 落在灰色区（$p$ 之上、$kq$ 之下）则拒绝；接受率 $=\displaystyle\frac{1}{k}$，高维指数下降。  
（4）**马尔科夫性（式13.7）**：$P(X_{t+1}\mid\cdots,X_{t-1},X_t)=P(X_{t+1}\mid X_t)$，无记忆；转移矩阵五性质：行和为 1、非负、时间齐次、$P^{(2)}=P\times P$、稳态 $\pi P=\pi$（式13.11）。  
（5）**稳态分布**：解 $\pi P=\pi$ 再加 $\displaystyle\sum_i\pi_i=1$；式(13.9) 天气链的正确解是 $\pi=\left(\displaystyle\frac{21}{46},\displaystyle\frac{13}{46},\displaystyle\frac{12}{46}\right)$，教材 13.3.1 的 $\left(\displaystyle\frac{6}{13},\displaystyle\frac{4}{13},\displaystyle\frac{3}{13}\right)$ 有误（见 13.7）。  
（6）**细致平稳（式13.13）**：$\pi(i)P(i,j)=\pi(j)P(j,i)$（任意 $i,j$，双向流量相等）；满足它 ⇒ 满足 $\pi P=\pi$，反之不成立。  
（7）**MH 接受率（式13.19）**：$\alpha(x_t,x')=\min\left\{1,\displaystyle\frac{\pi(x')Q(x_t\mid x')}{\pi(x_t)Q(x'\mid x_t)}\right\}$；对称提议时约成 $\min\left\{1,\displaystyle\frac{\pi(x')}{\pi(x_t)}\right\}$；$\pi$ 只需差常数倍。  
（8）**Gibbs（13.5）**：逐个变量从全条件 $\pi(x_i\mid x_{-i})$ 抽；二维：$x^{(t+1)}\sim\pi(x\mid y^{(t)})$，$y^{(t+1)}\sim\pi(y\mid x^{(t+1)})$；是接受率恒为 1 的 MH 特例。  
（9）**易错**：①MCMC 样本相关，有效样本量 $ESS$ 小于采样数；②burn-in 要丢，且不能代替收敛诊断；③接受率不是越高越好；④$\pi$ 是长期频率，不是某一天的天气概率；⑤教材 13.3.1 数值矛盾，推导题须用 $\pi P=\pi$ 自检；⑥教材 13.4 标题拼作“Metroplis-Hastings”（漏 t）。
