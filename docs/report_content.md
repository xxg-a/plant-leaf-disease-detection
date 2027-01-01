<<ABSTRACT_CN>>
植物叶片病害的定量检测对农业病害监测与精准施药具有重要意义。针对实验室受控条件下以褐色坏死斑为主要表现的叶部病害，本文设计并实现了基于颜色与形态学分析的检测系统，全程采用传统计算机视觉与经典机器学习方法，不使用深度学习。系统按任务类型正交划分为图像规范化、叶片分割测量、病斑检测、严重度评估与病害分类、人机交互可视化、性能评测六个模块：以超绿指数与Otsu阈值提取叶片掩膜，采用RGB、HSV、Lab阈值及K-means聚类分割病斑，经形态学精修与形状筛选后计算感染率，并基于47维手工特征训练随机森林分类器。在PlantVillage的6500张主实验集上，RGB与HSV平衡准确率分别为0.8487和0.8463，参数网格标定使Lab平衡准确率由0.541提升至0.777；随机森林在1453张独立验证集上准确率达94.77%。全38类54305张实验表明，本方法对褐变型坏死斑有效（感染率5.6%~31.1%），对白粉病、病毒及黄化型病害无效，适用范围明确。

<<KEYWORDS_CN>>关键词：颜色分割；形态学分析；HSV 空间；叶片病害；随机森林
<<PAGEBREAK>>
<<ABSTRACT_TITLE>>
<<ABSTRACT_EN_TITLE>>Detection of Plant Leaf Diseases Based on Color and Morphological Analysis
<<ABSTRACT_AUTHOR>>[待填写]
Leaf disease detection is important for agricultural monitoring and precision spraying. This paper presents a color- and morphology-based detection system for brown necrotic leaf diseases, using only traditional computer vision and classical machine learning without deep learning. The system comprises six orthogonal modules: image normalization, leaf segmentation, lesion detection, severity assessment and classification, interactive visualization, and performance evaluation. The leaf mask is obtained by the excess green index and Otsu thresholding; lesions are segmented by RGB, HSV and Lab thresholding plus K-means clustering, refined morphologically into an infection ratio, and classified by a random forest trained on 47 handcrafted features. On 6,500 PlantVillage images, RGB and HSV reach balanced accuracies of 0.8487 and 0.8463, and automatic calibration raises Lab from 0.541 to 0.777; the random forest attains 94.77% on 1,453 validation images. Tests on all 54,305 images confirm effectiveness for brown necrotic lesions (5.6%–31.1%) and invalidity for powdery mildew, viral and yellowing diseases.

<<KEYWORDS_EN>>Key words: color segmentation; morphological analysis; HSV color space; leaf disease; random forest
<<PAGEBREAK>>
<<TOC>>
<<DOCTITLE>>基于颜色与形态学分析的植物叶片病害检测系统
<<H1>>1 绪论
<<H2>>1.1 研究背景及意义
植物病害是制约农作物产量与品质的重要因素，叶部病害早期症状主要表现为叶片局部出现褐色或黑褐色坏死斑，及时、定量地测量病斑占叶片面积的比例，对病害监测、分级施药与损失评估具有直接价值。传统田间巡查依赖人工目测，主观性强、效率低且难以给出连续量化指标，因此借助数字图像处理实现病斑的自动分割与感染率测量，成为农业信息化的常见技术路径。

公开数据集的建设推动了该方向的发展。Mohanty等(2016)[1]发布的PlantVillage数据集在实验室受控纯色背景下采集，为颜色阈值与形态学方法提供了干净、可复现的实验条件。在受控场景中，健康叶片与褐色坏死斑在颜色空间中存在稳定差异，使得无需大规模标注与GPU训练即可完成定量检测，这既契合课程对算法可解释性与可复现性的要求，也便于明确界定方法的适用边界。

本课程设计面向数学学院数学与应用数学专业的工程实践要求，需完成数据分析、三个及以上任务正交且互不重叠的功能模块、经典评价指标的量化分析、系统可视化以及鲜明的AI与人机交互特点。据此，本系统全程采用传统计算机视觉与经典机器学习方法，不引入深度学习模型，将智能性落实于K-means颜色聚类、阈值参数自动网格标定以及基于47维手工特征的随机森林病害分类。其意义在于：以连续像素级感染率替代主观分级，以全量38类实验量化界定有效与失效范围，并在纯CPU环境下实现全量54305张图像的高效处理，为受控条件下褐变型叶部病害的定量检测提供一套可解释、可复现、可交互的完整方案。

<<H2>>1.2 国内外研究现状
植物病害图像检测大致沿两条技术路线展开：其一是基于颜色空间与形态学的传统方法，其二是基于深度卷积网络的数据驱动方法。

在传统方法方面，颜色指数的构造具有奠基意义。Meyer等(1998)[2]提出超绿指数ExG = 2G − R − B，用以增强绿色植物与土壤背景的对比，在杂草分割中取得99%以上的准确率，并结合纹理特征与判别分析完成分类，为本项目M2模块采用ExG提取叶片区域提供了直接依据。Camargo & Smith(2009)[3]针对棉花病害彩色图像进行病斑增强、分割与颜色、形状、纹理特征提取，输入支持向量机实现病害致病因子识别，其"手工特征+经典机器学习"范式与本项目的技术路线高度一致。近期，Dowarah等(2026)[4]系统整理了基于MATLAB的RGB→HSV阈值分割、形态学开闭与填洞精修、像素面积计算感染率的定量流程，明确指出HSV将色度与亮度分离、相对RGB对光照更鲁棒，但固定HSV阈值须针对不同物种、病害与成像条件重新标定，且仅适用于坏死斑、枯斑、腐烂斑等与健康组织对比明显的病害；黄洁琼等(2026)[5]在感兴趣区域内融合HSV阈值与超绿指数ExG对茶树炭疽病病斑精细分割，按病斑面积占比构建分级标准，自动测量结果与人工标注呈极显著相关（Pearson r = 0.946，P < 0.001）。上述工作共同支撑了本项目"HSV+ExG+形态学+面积占比分级"的设计与"限定适用范围+参数自动标定"两项关键决策。

在深度学习方面，邵明月等(2022)[6]系统综述了深度卷积网络在植物叶部病害检测与识别中的进展；Pandey等(2023)[7]汇总了2015—2023年间在PlantVillage上发表的48篇工作，指出AlexNet结合迁移学习在该数据集上表现最优，同时列举了K-means+GLCM+SVM、SVM+K-means+ANN等传统机器学习组合。然而，受控数据集上的高准确率并不等同于田间可用性：卷积网络作物病害识别综述[8]中的对比数据表明，轻量模型ULEN在PlantVillage上可达98.13%，迁移至木薯叶病数据集后骤降至54.97%，暴露出公开受控数据集与真实田间场景不匹配、泛化受限、可解释性弱等突出问题，且深度模型训练通常依赖GPU算力（如InceptionV3在单块GTX 1080Ti上每轮训练需3~4分钟）[9]。

综合上述现状，本项目选择传统计算机视觉与经典机器学习路线：分割与形态学天然适配连续感染率测量，参数网格标定保证跨颜色空间的公平比较，随机森林分类以明确的手工特征支撑可解释决策，并通过全38类实验量化给出褐变型坏死斑有效、白粉与病毒黄化型无效的边界，从而避免黑箱模型在跨场景下的不可控失效。

<<H2>>1.3 研究内容
系统按任务类型正交划分为六个功能模块，输入输出互不包含、算法族不同、评价指标各异，分别对应图像规范化、几何测量、缺陷检测、评估推理、人机交互与性能评测六类任务，构成完整闭环。各模块职责与源文件见表1-1，总体工作流程如图1-1所示。

<<TABLE>>表1-1 系统六大功能模块
| 模块 | 任务类型 | 核心算法 | 源文件 |
|---|---|---|---|
| M1 图像获取与规范化 | 数据变换 | 白平衡、高斯/中值滤波、RGB→HSV/Lab、超绿指数ExG、Otsu | src/preprocess.py |
| M2 叶片区域分割与几何测量 | 测量 | ExG+Otsu、填洞、最大连通域、实心度判据、凸包修复 | src/seg_leaf.py |
| M3 病斑检测与形态学特征提取 | 检测 | HSV/Lab/RGB阈值、K-means、开闭运算、轮廓简化、圆形度筛选 | src/seg_lesion.py |
| M4 病害严重度评估与决策 | 评估推理 | 感染率计算、等级分级、随机森林病害分类 | src/severity.py、src/disease.py |
| M5 人机交互与可视化 | 交互 | tkinter双栏对比、滑条实时调参、模型加载/训练 | src/gui_app.py |
| M6 算法性能评测与对比分析 | 评测 | 混淆矩阵、IoU/Dice、Kappa、参数网格标定 | src/evaluate.py、calibrate.py、experiments.py |

<<IMG>>results/figures/workflow.png | 图1-1 系统总体工作流程图
其中，公共形态学与特征函数封装于src/morphology.py、src/features.py，全部算法参数与标定网格集中于config.py，命令行入口为main.py。全文组织如下：第2章概述相关技术原理与数学表达；第3章介绍数据集与预处理；第4章详述各模块设计与评价指标；第5章给出性能评测、适用范围验证与优化；第6章说明可视化与使用方法；第7章总结并展望未来工作。

<<H1>>2 相关技术概述
<<H2>>2.1 颜色空间及其转换
RGB空间以红(R)、绿(G)、蓝(B)三通道描述像素，物理直观但色度与亮度耦合，对光照变化敏感。HSV空间将颜色解耦为色相H、饱和度S与明度V：在OpenCV中H取值范围为0~179（对应0°~360°），S与V取值范围为0~255。设r、g、b为归一化后的三通道值，Δ = max(r, g, b) − min(r, g, b)，则V = max(r, g, b)，S = Δ / max(r, g, b)，H由最大通道所在区间分段确定并乘以30转换为0°~360°标度。褐色坏死斑通常落在H≤30（低色相）且饱和度较高的区域，故可用H与S联合约束加以提取，避免阴影区暗绿叶被误判。

Lab空间由亮度L与色度通道a、b组成，其中a通道表征红—绿方向，对红绿差异最为敏感，取值越大越偏红。病斑相对于健康绿叶在a通道上显著偏高，因此Lab的a通道可作为独立于HSV的病斑判据。可见光波段常用的颜色空间还包括归一化绿红差等颜色因子，不同空间对光照条件的敏感性各异，这是第5章开展四方法对比的理论基础。

<<H2>>2.2 超绿指数与Otsu自适应阈值
超绿指数定义为ExG = 2G − R − B，理论取值区间为[−255, 510]。绿色植物区域G通道占优，ExG为正且数值较高；褐色病斑与浅灰白背景的ExG明显偏低，因而该指数能有效增强叶片与背景、病斑的对比。为免去人工设定固定阈值，系统采用Otsu法自适应确定分割门限：设图像灰度分为两类，类间方差为σ_B² = ω_0ω_1(μ_0 − μ_1)²，其中ω_0、ω_1为两类像素占比，μ_0、μ_1为两类均值，遍历所有可能阈值取使σ_B²最大者作为最优阈值。ExG与Otsu的结合构成了M2叶片掩膜提取的核心。

<<H2>>2.3 形态学运算与形状特征
数学形态学以结构元素B对集合A进行腐蚀与膨胀。开运算定义为A∘B = (A⊖B)⊕B，可去除孤立噪点、平滑轮廓而不显著改变区域面积；闭运算定义为A•B = (A⊕B)⊖B，可填补目标内部细小孔洞并连接邻近断裂。孔洞填充用于恢复重度病害叶片内部被病斑打断的区域，取最大连通域则剔除背景残片。

轮廓形状以圆形度与实心度刻画。圆形度定义为C = 4πA / P²，其中A为轮廓面积、P为周长，圆越规则C越接近1；实心度定义为S_solid = A / A_hull，即轮廓面积与其凸包面积之比，反映区域饱满程度。由于锯齿状大病斑的原始周长偏大，需先以道格拉斯—普克算法approxPolyDP(ε = 0.01P)简化轮廓再计算圆形度，避免因边界锯齿造成误筛。

<<H2>>2.4 经典机器学习方法
K-means聚类以最小化簇内平方误差为目标，即min Σ_k Σ_{x∈C_k} ||x − μ_k||²，通过交替分配样本与更新簇心迭代收敛。系统对叶片区域内像素在颜色特征上做无监督聚类，将健康绿、褐黄与黑褐等区域分离，作为阈值法的对照与补充，体现传统机器学习的自组织能力。

随机森林由B棵决策树集成，对样本自助采样并在节点随机选取特征子集分裂，分类结果由各树投票确定。相比单棵决策树，随机森林对噪声与特征冗余更稳健，且可基于手工特征给出可解释的病害判别。参数网格标定则是在训练子集上遍历候选参数组合，以图像级平衡准确率为目标函数选取最优参数，并以固定步长扫描决策阈值，属于典型的参数寻优而非深度学习训练。上述四类方法共同构成系统的"智能性"落点。

<<H1>>3 数据准备
<<H2>>3.1 数据集获取
实验采用公开PlantVillage数据集。原始论文[1]记载规模为54306张，涵盖14种作物、26种病害及健康样本共38类，于实验室受控条件下采集；本项目本地使用其54305张划分，图像规格为256×256 JPG、浅灰白纯色背景，按官方划分含train 43444张与val 10861张，存放于C:/Users/62589/Desktop/PlantVillage。

为聚焦颜色一致的褐变型坏死斑，构建6500张主实验集，由番茄早疫(1000)、番茄晚疫(1909)、马铃薯早疫(1000)、马铃薯晚疫(1000)与番茄健康(1591)五类组成，类别分布见表3-1。此外，以全部38类54305张作为适用范围验证集。病害分类器面向健康、早疫病、晚疫病三类，train抽样4606张（healthy 3406 + early 600 + late 600），val独立验证1453张。为杜绝数据泄漏，参数标定仅在train上进行，评测仅在val上进行，二者不重叠；主实验集全量指标则在val对应样本上统计。

<<TABLE>>表3-1 主实验集类别分布
| 类别 | 样本数 | 类别属性 |
|---|---|---|
| 番茄早疫 | 1000 | 褐变型坏死斑（病害） |
| 番茄晚疫 | 1909 | 褐变型坏死斑（病害） |
| 马铃薯早疫 | 1000 | 褐变型坏死斑（病害） |
| 马铃薯晚疫 | 1000 | 褐变型坏死斑（病害） |
| 番茄健康 | 1591 | 健康对照 |
| 合计 | 6500 | — |

<<H2>>3.2 数据预处理
M1模块对原始图像执行规范化处理。首先解决中文路径读图问题：项目目录含中文字符，cv2.imread直接返回None，改用np.fromfile读取字节流后经cv2.imdecode解码，保证批量读取稳定。其次采用灰度世界白平衡消除实验室光照色偏，并按config.py默认参数依次进行高斯滤波（GAUSS_KSIZE=5，GAUSS_SIGMA=1.2）与中值滤波（MEDIAN_KSIZE=5）双路去噪，前者平滑高斯噪声、后者抑制椒盐噪声。随后完成RGB→HSV与RGB→Lab颜色空间转换，并计算超绿指数ExG与Otsu阈值，为M2叶片分割与M3病斑候选生成提供规范化输入。划分层面严格保持train/val隔离，标定数据与评测数据不交叉，确保后续指标不受过拟合污染。

<<H2>>3.3 数据集描述性分析
对主实验集6500张图像运行HSV病斑分割，统计各类别感染率均值与标准差，结果如图3-1所示。四类病害的平均感染率集中于10.48%~17.35%，标准差约10~14个百分点，反映病斑面积在样本间分布较离散；番茄健康类平均感染率仅1.04%、标准差1.75，与病害类形成清晰分离。该分布既说明感染率作为判别量具备良好的类间可分性，也提示早期小病斑样本存在漏检风险。各类别感染率与检出率的完整数值见5.2节表5-3。

<<IMG>>results/figures/ratio_by_class.png | 图3-1 主实验集各类别感染率均值与标准差

<<H1>>4 方法选择、设计与应用
<<H2>>4.1 M1图像获取与规范化
M1以中文路径安全读取为入口，对图像依次执行白平衡、高斯/中值滤波、RGB→HSV/Lab转换、ExG计算与Otsu阈值求解，输出规范化图像及多颜色空间表示。关键默认参数取自config.py：GAUSS_KSIZE=5、GAUSS_SIGMA=1.2、MEDIAN_KSIZE=5、USE_WB=True。该模块只负责数据质量，输出为图像本身，与后续分割模块解耦。

<<H2>>4.2 M2叶片区域分割与几何测量
M2以ExG配合Otsu阈值提取叶片前景，经孔洞填充、闭运算（LEAF_CLOSE=11）平滑边缘后取最大连通域，输出叶片掩膜与面积、周长等几何量；叶片掩膜像素数即M4感染率计算的分母，须取自M2而非整幅图像。针对重度病害叶片因褐色病斑ExG偏低导致掩膜断裂的问题，引入实心度判据：当轮廓实心度低于LEAF_SOLIDITY=0.85时，以凸包修复断裂区域，但将扩展范围严格限制在"凸包 ∩ 原掩膜膨胀LEAF_HULL_ITER=12次"之内，既补全叶面又不引入远处背景。相关辅助参数包括LEAF_S_MIN=25、LEAF_EXG_OFF=10。叶片分割方案的对比效果见图4-2。

<<H2>>4.3 M3病斑检测与形态学特征提取
M3在叶片掩膜内生成病斑候选，提供四类可切换方法：HSV阈值、Lab阈值、RGB阈值与K-means聚类。config.py默认初值分别为：HSV范围LESION_H_MAX=30、LESION_S_MIN=40、LESION_V_MIN=25、LESION_V_MAX=200、暗斑阈值LESION_DARK_V=80；Lab阈值LESION_LAB_A=138；RGB色差阈值LESION_RGB_D=10；K-means簇数KMEANS_K=3、a通道阈值KMEANS_A_MIN=130。需注意，上述为默认初值，标定后的最优参数见4.5节表4-1，二者不得混用。

候选掩膜先做形态学开运算（OPEN_K=3）去孤立噪点、闭运算（CLOSE_K=5）填补病斑内部孔洞，再经三重伪斑过滤：面积阈值MIN_AREA=15剔除细碎噪声；轮廓经approxPolyDP(ε=0.01P)简化后计算圆形度，以MIN_CIRC=0.12、MAX_ASPECT=6.0约束形状，但面积≥BIG_AREA=300px的大块病斑跳过形状过滤以防被圆形度误杀；检测前将叶区掩膜内缩LESION_EDGE=2px，削去贴边叶缘伪影。最终输出病斑掩膜及逐斑面积、周长、圆形度、数量等特征，检测结果可视化见图4-1。

<<IMG>>results/figures/demo.png | 图4-1 检测结果可视化（原图/叶片掩膜/病斑掩膜）
<<IMG>>results/figures/leaf_variants.png | 图4-2 叶片分割方案对比

<<H2>>4.4 M4严重度评估与病害分类
M4包含严重度分级与病害类型判别两部分。感染率定义为r = 病斑总面积 / 叶片总面积，并设MIN_LEAF_COVERAGE=0.01作为有效检测下限。严重度按硬阈值分级，分级区间由GRADE参数给定：r < 0.05为健康，0.05 ≤ r < 0.20为轻度，0.20 ≤ r < 0.50为中度，r ≥ 0.50为重度。需要说明，方案阶段设计的模糊隶属度分级尚未接入，M4当前采用上述硬阈值分级。

病害类型判别采用随机森林分类器，输入47维手工特征，涵盖叶片HSV直方图、Lab统计、纹理以及病斑形状与颜色特征；模型管线为标准标准化StandardScaler与随机森林RandomForest(300树)，在三类病害训练集上拟合，输出健康、早疫病、晚疫病判别结果。

<<H2>>4.5 M6评价指标体系与参数标定
M6构建图像级与掩膜级两层评价指标。设TP、FP、FN、TN分别为真阳、假阳、假阴、真阴样本数，则：准确率Accuracy = (TP + TN)/(TP + FP + FN + TN)；精确率Precision = TP/(TP + FP)；召回率Recall = TP/(TP + FN)；特异度Specificity = TN/(TN + FP)；F1 = 2·Precision·Recall/(Precision + Recall)；平衡准确率Balanced Accuracy = (Recall + Specificity)/2；马修斯相关系数MCC = (TP·TN − FP·FN)/√[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]；Kappa = (p_o − p_e)/(1 − p_e)，其中p_o为观测一致率、p_e为随机期望一致率。对二值掩膜，交并比IoU = |P∩G|/|P∪G|，Dice = 2|P∩G|/(|P| + |G|)。由于尚缺人工标注的真值掩膜，本系统所给IoU/Dice仅用于四种方法之间的掩膜一致性互比，而非与人工真值的像素级误差度量。

参数自动网格标定在train集等间隔抽样400张（4类病害+1类健康）上进行，遍历各方法参数网格（HSV 48组、Lab 5组、RGB 5组、K-means 12组），以图像级平衡准确率为目标函数，再以0.01步长扫描决策阈值，标定结果见表4-1。标定后HSV最优参数为h≤30、S≥30、V_dark=90、决策阈值4%，Lab为a≥126、阈值2%，RGB为r−g>0且r−b>0、阈值5%，K-means为k=4、a≥128、阈值9%。

<<TABLE>>表4-1 参数自动标定结果
| 方法 | 默认平衡准确率 | 标定后 | 最优参数 | 决策阈值 |
|---|---|---|---|---|
| HSV | 0.828 | 0.872 | h≤30, S≥30, V_dark=90 | 4% |
| Lab | 0.541 | 0.777 | a≥126 | 2% |
| RGB | 0.689 | 0.861 | r−g>0 且 r−b>0 | 5% |
| K-means | 0.569 | 0.705 | k=4, a≥128 | 9% |

<<H1>>5 方法性能评估与优化
<<H2>>5.1 颜色空间分割效果对比
在主实验集6500张图像上，对四种方法分别采用标定后参数进行全量评测，结果见表5-1，指标对比与各类别平均感染率对比分别见图5-1、图5-2。

<<TABLE>>表5-1 四种颜色空间分割方法全量评测指标对比
| 方法 | 准确率 | 精确率 | 召回率 | 特异度 | F1 | 平衡准确率 | MCC | Kappa | 单张耗时 |
|---|---|---|---|---|---|---|---|---|---|
| RGB | 0.8225 | 0.9610 | 0.7973 | 0.9001 | 0.8715 | 0.8487 | 0.6199 | 0.5922 | 1.35 ms |
| HSV | 0.8089 | 0.9674 | 0.7731 | 0.9195 | 0.8594 | 0.8463 | 0.6088 | 0.5727 | 1.35 ms |
| Lab | 0.8465 | 0.8931 | 0.9051 | 0.6656 | 0.8990 | 0.7853 | 0.5790 | 0.5788 | 1.35 ms |
| K-means | 0.6618 | 0.9275 | 0.5991 | 0.8554 | 0.7280 | 0.7273 | 0.3910 | 0.3320 | 1.35 ms |

<<IMG>>results/figures/colorspace_metrics.png | 图5-1 四种方法评价指标对比
<<IMG>>results/figures/colorspace_ratio.png | 图5-2 各类别平均感染率对比

实验表明：第一，RGB与HSV整体打平，RGB平衡准确率0.8487略高于HSV的0.8463，二者精确率均超过0.96，说明在实验室纯色背景下褐色病斑的R通道相对G通道差值已足够显著；但RGB判据r−g>0且r−b>0对偏红背景敏感，而HSV的饱和度约束天然更鲁棒，故工程上仍以HSV为默认推荐。第二，Lab召回率最高（0.9051）而特异度最低（0.6656），a通道对轻微色偏过于敏感，容易把健康叶老化区域误判为病斑，适合"宁可错检不可漏检"的场景。第三，K-means在无监督条件下最弱，平衡准确率仅0.7273，对光照与簇数、阈值联合标定敏感，但作为智能性体现仍具价值。第四，参数标定对公平比较至关重要：Lab默认平衡准确率仅0.541，标定后提升至0.777，若不标定即对比会被误判为最差方法（初始a≥138时召回率仅9%），可见"哪种颜色空间更好"高度依赖参数是否经过标定。

<<H2>>5.2 掩膜一致性与各类别检出分析
以HSV分割结果为参考基准，在300张图像上计算其余三种方法的掩膜一致性，结果见表5-2；HSV在主实验集各类别上的平均感染率与检出率见表5-3。

<<TABLE>>表5-2 掩膜一致性（以 HSV 为参考基准，300 张）
| 方法 | IoU | Dice |
|---|---|---|
| RGB | 0.6151 | 0.7061 |
| Lab | 0.3913 | 0.5094 |
| K-means | 0.2142 | 0.2856 |

<<TABLE>>表5-3 HSV 主实验集各类别感染率与检出率
| 类别 | 样本数 | 平均感染率 | 标准差 | 检出率 |
|---|---|---|---|---|
| 马铃薯早疫 | 1000 | 17.35% | 12.96 | 96.2% |
| 番茄早疫 | 1000 | 12.73% | 11.45 | 73.5% |
| 番茄晚疫 | 1909 | 14.10% | 14.26 | 75.1% |
| 马铃薯晚疫 | 1000 | 10.48% | 10.35 | 66.4% |
| 番茄健康 | 1591 | 1.04% | 1.75 | 8.1%（误报） |

需如实说明，表5-2的IoU与Dice为四种方法之间的掩膜一致性互比，以HSV为参考基准，并非与人工标注真值（GT）的像素级对比；目前尚缺人工GT基准，因此不涉及像素级IoU/Dice/RMSE的绝对精度结论。互比结果显示RGB与HSV的IoU为0.6151，明显高于Lab（0.3913）与K-means（0.2142），印证颜色空间选择会实质改变分割行为。表5-3显示四类病害检出率介于66.4%~96.2%，马铃薯早疫最高（96.2%）、马铃薯晚疫最低（66.4%）；健康类平均感染率仅1.04%，误报率控制在8.1%，与病害类形成清晰分离。

<<H2>>5.3 适用范围验证
为量化界定方法边界，对全部38类54305张图像运行HSV方法并统计平均感染率，分布见图5-3，按病害类型归纳的有效性边界见表5-4。

<<IMG>>results/figures/scope_38classes.png | 图5-3 38 类全部病害平均感染率分布
<<TABLE>>表5-4 不同病害类型的有效性边界
| 病害类型 | 代表类别与平均感染率 | 感染率区间 | 方法有效性 |
|---|---|---|---|
| 褐变型坏死斑 | 桃细菌性斑点31.1%、草莓叶焦19.8%、玉米锈病19.6%、马铃薯早疫17.4%、番茄晚疫14.1% | 5.6%~31.1% | 有效 |
| 白粉/霉层型 | 南瓜白粉病3.8%、樱桃白粉病2.1% | 2.1%~3.8% | 无效（低于阈值） |
| 病毒/黄化型 | 番茄花叶病毒0.3%、番茄黄化曲叶病毒4.0% | 0.3%~4.0% | 无效 |
| 健康对照 | 各类healthy | 0.1%~2.0% | 正确判为健康 |

实验表明，颜色阈值法的有效性严格取决于病斑是否为褐变型坏死斑：此类病害与健康叶片色差明显，感染率稳定落在5.6%~31.1%；而白粉病的白色霉层、花叶病毒与黄化型的黄绿花斑在HSV空间中的色相与健康叶片高度重叠，无论怎样调参都无法可靠分割，感染率低于分级阈值。该结论以硬数据支撑了"限定适用范围"的设计决策，并明确本系统对褐色/黑褐色坏死斑类叶部病害有效、对白粉病与病毒黄化型病害无效。

<<H2>>5.4 病害分类模型评估
随机森林分类器在val集1453张独立样本上的准确率为94.77%，分类报告见表5-5，混淆矩阵见图5-4（行=真实、列=预测，顺序为早疫/健康/晚疫，数值为[[164,15,21],[1,1046,6],[8,25,167]]）。

<<TABLE>>表5-5 病害分类报告
| 类别 | 精确率P | 召回率R | F1 | 支持数 |
|---|---|---|---|---|
| early_blight（早疫病） | 0.948 | 0.820 | 0.879 | 200 |
| healthy（健康） | 0.963 | 0.993 | 0.978 | 1053 |
| late_blight（晚疫病） | 0.861 | 0.835 | 0.848 | 200 |

<<IMG>>results/figures/confusion_matrix.png | 图5-4 病害分类混淆矩阵（val 集）
由表5-5可见，健康类F1达0.978、召回率0.993，误判极少；早疫病与晚疫病因同属褐色坏死斑、形态相近，F1分别为0.879与0.848，主要误差为早疫病误判为晚疫病21张、晚疫病误判为健康25张。47维手工特征配合300棵决策树在纯CPU条件下即可完成训练与推理，体现了经典机器学习的可解释性与效率优势。

<<H2>>5.5 时间复杂度与关键问题优化
全量54305张图像的运行效率测试结果如下：单进程平均5.14 ms/张，处理54305张约需4.7分钟；8进程并行降至1.35 ms/张，全量约1.2分钟。传统方法在CPU上即可完成全量评测，无需GPU，且四方法在8进程并行的单张耗时均为1.35 ms。开发过程中实际暴露并逐一修复的五种关键技术问题与解决方法归纳见表5-6。

<<TABLE>>表5-6 五种关键技术问题与解决方法
| 序号 | 关键技术问题 | 解决方法 | 效果 |
|---|---|---|---|
| 1 | 中文路径读图失败，cv2.imread返回None | 采用np.fromfile读取字节流后以cv2.imdecode解码 | 保证中文目录下批量读取稳定 |
| 2 | 重度病害图叶片掩膜断裂，面积严重低估 | 实心度<0.85时以凸包修复，且限制于"凸包 ∩ 原掩膜膨胀12次" | 健康叶误检3.7%→1.04%，不引入远处背景 |
| 3 | 背光暗绿叶被误判为病斑 | 暗斑规则同时限定色相H≤30（褐色范围） | 避免阴影区绿色区域命中 |
| 4 | 大块病斑被圆形度误杀 | approxPolyDP(ε=0.01P)简化后计算圆形度，面积≥300px跳过形状过滤 | 保留锯齿边界的大病斑 |
| 5 | 叶缘干扰导致健康叶误报 | 检测前叶区掩膜内缩2px（LESION_EDGE=2） | 健康叶误报28.9%→1.04%，HSV特异度0.71→0.92 |

上述五项均为开发过程中实际暴露并逐一修复的问题，其解决过程构成对分割流程的针对性优化，其中叶缘内缩与凸包修复直接改善了误报控制，使HSV特异度提升至0.9195、健康类平均感染率降至1.04%。

<<H1>>6 系统可视化设计与使用
M5模块基于tkinter构建图形用户界面，采用双栏对比布局：左栏显示原图与病斑轮廓叠加，右栏显示二值分割图或伪彩图，支持显示模式切换；底部集成参数滑条与数据面板，可实时调节高斯核、开/闭运算核、HSV的H/S/V范围等参数，拖动即重算并刷新两幅结果，数据面板同步输出叶片面积、病斑面积、感染率、严重度等级、病斑数与处理耗时。界面提供模型加载与训练入口，可载入已训练的随机森林分类器并输出感染率与病害类型（健康/早疫病/晚疫病）判别结果，同时支持单图、文件夹与批量处理及CSV导出。系统GUI实际运行界面见图6-1。

<<IMG>>results/figures/gui_screenshot.png | 图6-1 系统 GUI 运行界面
除图形界面外，main.py提供命令行使用方式，便于批量复现实验：单图检测执行python main.py --image <图片路径>，演示结果生成执行python main.py --demo，批量处理导出CSV执行python main.py --batch 10；参数自动标定执行python calibrate.py --per 80，val集全量评测执行python experiments.py --full --split val，全38类评测执行python experiments.py --full --split all --all-classes，报告图表生成执行python report_figures.py；图形界面启动命令为python src/gui_app.py。完整的程序清单与结果文件见附录。

<<H1>>7 总结
本文围绕实验室受控条件下以褐色/黑褐色坏死斑为主要表现的叶部病害，设计并实现了一套基于颜色与形态学分析的检测系统，全程采用传统计算机视觉与经典机器学习方法，不使用深度学习。主要成果包括：其一，按任务类型正交划分六个互不重叠的功能模块，以超绿指数与Otsu阈值提取叶片掩膜，以实心度判据与受限凸包修复应对重度病害叶片断裂，以叶缘内缩与轮廓简化等五项优化抑制误检漏检；其二，在6500张主实验集上完成RGB、HSV、Lab与K-means四种方法的全量评测，RGB与HSV平衡准确率分别为0.8487与0.8463，参数自动网格标定使Lab平衡准确率由0.541提升至0.777，揭示了参数标定对颜色空间公平比较的决定性作用；其三，基于47维手工特征训练随机森林病害分类器，在1453张独立验证集上取得94.77%准确率；其四，通过全38类54305张实验量化界定适用范围，褐变型坏死斑感染率5.6%~31.1%判定有效，白粉病、花叶病毒与黄化型病害判定无效，8进程并行下单张耗时1.35 ms、全量约1.2分钟，可在纯CPU环境完成。

系统的智能性落点在于K-means颜色聚类、阈值参数自动网格标定与随机森林病害分类三项经典机器学习机制，而非依赖大规模数据与深度网络的端到端拟合；适用范围的明确限定与可解释的分割规则，使结论可复现、可核查，规避了深度模型跨场景泛化骤降的风险。

现阶段仍存在不足，后续工作拟从三方面推进：一是HSV召回率约0.77仍有提升空间，漏检主要集中于病斑面积小、颜色偏暗的早期病害样本，需针对性改进小目标检测；二是像素级IoU/Dice与面积占比RMSE尚缺人工标注真值基准，计划借助GUI的人机交互修正功能半自动标注40~50张样本以构建基准，实现与人工标注的定量对比；三是方案阶段设计的模糊隶属度分级尚未接入，后续拟以连续隶属度替代硬阈值分级并输出分级置信度，进一步提升评估的平滑性与可解释性。此外，K-means方法的簇数与a通道阈值需联合标定，鲁棒性亦有待加强。

<<H1>>参考文献
[1] Mohanty S P, Hughes D P, Salathé M. Using deep learning for image-based plant disease detection[J]. Frontiers in Plant Science, 2016, 7: 1419. DOI: 10.3389/fpls.2016.01419. https://doi.org/10.3389/fpls.2016.01419.
[2] Meyer G E, Mehta T, Kocher M F, Mortensen D A, Samal A. Textural imaging and discriminant analysis for distinguishing weeds for spot spraying[J]. Transactions of the ASAE, 1998, 41(4): 1189-1197. DOI: 10.13031/2013.17244. https://elibrary.asabe.org/azdez.asp?AID=17244&t=2.
[3] Camargo A, Smith J S. Image pattern classification for the identification of disease causing agents in plants[J]. Computers and Electronics in Agriculture, 2009, 66(2): 121-125. DOI: 10.1016/j.compag.2009.01.003. https://doi.org/10.1016/j.compag.2009.01.003.
[4] Dowarah B, Borah P, Laskar R A, Yasin A, Kashyap A, Neog B. A MATLAB-based image processing protocol for quantitative differentiation of diseased and healthy plant tissue from digital leaf images[J]. Bio-protocol, 2026, PMC13507964. https://en.bio-protocol.org/cn/bpdetail?id=5798&type=0.
[5] 黄洁琼, 邓卓然, 任恒泽, 吕务云, 陆梦倩, 王新超, 陈雅楠, 王玉春. 基于深度学习与颜色特征规则的茶树炭疽病病斑量化分析[J]. 茶叶科学, 2026. DOI: 10.13305/j.cnki.jts.2026.03.007. https://caas.agrijournal.com.cn/article/detail/319710ab78024a0a812ad1b9c58ddef2.
[6] 邵明月, 张建华, 冯全, 柴秀娟, 张凝, 张文蓉. 深度学习在植物叶部病害检测与识别的研究进展[J]. 智慧农业(中英文), 2022, 4(1). https://www.smartag.net.cn/article/2022/2096-8094/2096-8094-2022-4-1-29/T5.html.
[7] Pandey V, Tripathi U, Singh V K, Gaur Y S, Gupta D. Survey of accuracy prediction on the PlantVillage dataset using different ML techniques[J]. EAI International Journal for IoT, 2023. DOI: 10.4108/eetiot.4578. https://pdfs.semanticscholar.org/c7da/57e0a4cd49b6f40ba198aebe6dd8203ccf6a.pdf.
[8] Research progress on crop diseases identification based on convolutional neural network[EB/OL]. SinoAgriTech. https://sinoagritech.com/paper/research-progress-on-crop-diseases-identification-based-on-convolutional-neural-network-164143.
[9] How convolutional neural networks diagnose plant disease[J/OL]. PMC7706313. https://pmc.ncbi.nlm.nih.gov/articles/PMC7706313/.

<<H1>>附录
程序清单文件表如下，项目根目录为C:/Users/62589/Desktop/课设/a。

<<TABLE>>附表1 程序文件清单
| 文件 | 职责 |
|---|---|
| config.py | 全部算法参数与标定网格集中管理 |
| main.py | 命令行入口：单图/演示/批量 |
| experiments.py | 颜色空间对比实验、大规模评测 |
| calibrate.py | 参数网格搜索与决策阈值标定 |
| report_figures.py | 报告图表生成 |
| src/preprocess.py | M1：白平衡、去噪、颜色空间转换、ExG、Otsu |
| src/seg_leaf.py | M2：叶片分割与凸包修复 |
| src/seg_lesion.py | M3：四类分割器 + 形状筛选 |
| src/morphology.py、src/features.py | 形态学运算、轮廓与形状特征 |
| src/severity.py | M4：感染率与分级 |
| src/disease.py | M4：随机森林病害分类 |
| src/evaluate.py | M6：全部评价指标 |
| src/gui_app.py | M5：tkinter交互界面 |

常用运行命令如下：

python main.py --demo（结果图生成）；python main.py --image <图片路径>（单图检测）；python main.py --batch 10（批量处理导出CSV）；python src/gui_app.py（图形界面）；python calibrate.py --per 80（参数自动标定）；python experiments.py --full --split val（val集全量评测）；python experiments.py --full --split all --all-classes（全38类评测）；python report_figures.py（报告图表生成）。

结果文件清单如下：

<<TABLE>>附表2 实验结果文件清单
| 文件 | 内容 |
|---|---|
| results/metrics_methods.csv | 四方法图像级指标汇总 |
| results/metrics_by_class_main.csv | 主实验集6500张各类别指标 |
| results/metrics_by_class_all38.csv | 全38类54305张各类别指标 |
| results/metrics_agreement.csv | 掩膜一致性（IoU/Dice） |
| results/best_params.json | 标定得到的最优参数与决策阈值 |
| results/disease_model.joblib | 随机森林病害分类模型 |
| results/figures/colorspace_metrics.png | 四方法指标对比图 |
| results/figures/colorspace_ratio.png | 各类别平均感染率对比图 |
| results/figures/scope_38classes.png | 38类感染率分布（适用范围论据） |
| results/figures/ratio_by_class.png | 主实验集各类感染率 |
| results/figures/demo.png | 检测结果可视化（原图/叶片掩膜/病斑掩膜） |
| results/figures/leaf_variants.png | 叶片分割方案对比 |
| results/figures/confusion_matrix.png | 病害分类混淆矩阵（val集） |
| results/figures/gui_screenshot.png | GUI实际运行界面截图 |
| results/figures/workflow.png | 系统总体工作流程图 |
