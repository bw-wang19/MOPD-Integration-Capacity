# 多教师在线策略蒸馏(MOPD)
## 起源与部署
### MiMo-V2-Flash 技术报告(提出 MOPD)
### MOPD 论文(ICML 2026)
### 工业部署
#### DeepSeek-V4:>10 专才,全词表反向 KL
#### Solar Open 2:12 专才
#### Kwai Keye-VL-2.0:13 教师
#### Kimi K3:9 教师
#### GLM-5 / Nemotron-Cascade 2 / Motif 3
## 已拥挤的方法方向
### 领域调度与配比
#### Open-MOPD
#### D3-MOPD
#### Nash-MOPD
#### RDS-MOPD
#### DN-MOPD
### 教师加权与路由
#### TrustMOPD
#### CA-MOPD
#### Every Token Needs Its Own Teacher
#### MOPD-Router / VG-OPD / H-OPD
### 梯度冲突与优化器
#### UP-MOPD / GP-MOPD
#### SF-MOPD
#### CaMOPD
### 合并与蒸馏
#### Fisher-Geometric(RGBM)
#### Uni-MOPD
#### Branch and Consolidate
#### 迭代合并 / P²-MOPD
### 表征层
#### Latent-MOPD
#### Δ-MOPD
### 效率
#### SH-OPD
#### PromptSD
#### OmniOPD
### 跨词表
#### BPM / CAST / ACTD
#### Breaking the Tokenizer Barrier
#### Lightning OPD 2.0
### 应用
#### GUI 智能体
#### VLA 与机器人
#### 语音识别
#### 奖励模型
#### 持续学习
## 机理与理论
### MOPD 与 Fisher 合并二阶等价
### 教师梯度近正交,Adam 使更新趋同
### 教师影响跨领域扩散与跷跷板
### 共享模式整合与冲突模式塌缩
### 强教师不一定是好教师
## 未被覆盖的问题
### 候选 1:教师数量扩展与学生容量(首选)
#### 预算稀释 vs 容量干扰
#### 教师数量 vs 教师间冲突
#### 大 K 下重测已有修正方法
#### 训练前预测差距弥合率
### 候选 2:一个坏教师的病理传播
#### 自然产生的 RL reward hacking
#### 有覆盖领域 vs 无覆盖领域
#### 跨教师一致性防御
### 候选 3:专才训练多久
#### 教师强度 / 可教性 / 可合并性
#### 专才 RL 与蒸馏的算力分配
### 候选 4:MOPD 方法统一复评
### 候选 5:开放式领域的 MOPD
