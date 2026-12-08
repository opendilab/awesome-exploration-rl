<div id="top"></div>

# Awesome Exploration Methods in Reinforcement Learning 

`Updated on 2026.05.18`

- Here is a collection of research papers for **Exploration methods in Reinforcement Learning (ERL)**.
The repository will be continuously updated to track the frontier of ERL. Welcome to follow and star!

- The balance of **exploration and exploitation** is one of the most central problems in reinforcement learning.
In order to give readers an intuitive feeling for exploration, we provide a visualization of a typical hard exploration environment in [MiniGrid](https://github.com/Farama-Foundation/Minigrid) below.
In this task, a series of actions to achieve the goal often require dozens or even hundreds of steps, in which the agent needs to fully explore different state-action spaces 
in order to learn the skills required to achieve the goal.

<p align="center">
  <img src="./assets/minigrid_hard_exploration.png" alt="minigrid_hard_exploration" width="40%" height="40%" /><br>
  <em style="display: inline-block;">A typical hard-exploration environment: MiniGrid-ObstructedMaze-Full-v0.</em>
</p>

## Table of Contents

- [Awesome Exploration Methods in Reinforcement Learning](#awesome-exploration-methods-in-reinforcement-learning)
  - [Table of Contents](#table-of-contents)
  - [A Taxonomy of Exploration RL Methods](#a-taxonomy-of-exploration-rl-methods)
  - [Papers](#papers)
    - [ICML 2026](#icml-2026)
    - [ICLR 2026](#iclr-2026)
    - [NeurIPS 2025](#neurips-2025)
    - [ICML 2025](#icml-2025)
    - [ICLR 2025](#iclr-2025)
    - [NeurIPS 2024](#neurips-2024)
    - [ICML 2024](#icml-2024)
    - [ICLR 2024](#iclr-2024)
    - [NeurIPS 2023](#neurips-2023)
    - [ICML 2023](#icml-2023)
    - [ICLR 2023](#iclr-2023)
    - [NeurIPS 2022](#neurips-2022)
    - [ICML 2022](#icml-2022)
    - [ICLR 2022](#iclr-2022)
    - [NeurIPS 2021](#neurips-2021)
    - [Classic Exploration RL Papers](#classic-exploration-rl-papers)
  - [Contributing](#contributing)
  - [License](#license)


## A Taxonomy of Exploration RL Methods

<details open>
<summary>(Click to Collapse)</summary>

In general, we can divide reinforcement learning process into two phases: *collect* phase and *train* phase.
In the *collect* phase, the agent chooses actions based on the current policy and then interacts with the environment to collect useful experience.
In the *train* phase, the agent uses the collected experience to update the current policy to obtain a better performing policy.

According to the phase the exploration component is explicitly applied, we simply divide the methods in `Exploration RL` into two main categories: `Augmented Collecting Strategy`, `Augmented Training Strategy`:

- `Augmented Collecting Strategy` represents a variety of different exploration strategies commonly used in the *collect* phase, which we further divide into *four* categories:
  - `Action Selection Perturbation`
  - `Action Selection Guidance`
  - `State Selection Guidance`
  - `Parameter Space Perturbation`

- `Augmented Training Strategy` represents a variety of different exploration strategies commonly used in the *train* phase, which we further divide into *seven* categories:
  - `Count Based`
  - `Prediction Based`
  - `Information Theory Based`
  - `Entropy Augmented`
  - `Bayesian Posterior Based`
  - `Goal Based`
  - `(Expert) Demo Data`

> Note that there may be overlap between these categories, and an algorithm may belong to several of them. 
> For other detailed survey on exploration methods in RL, you can refer to [Tianpei Yang et al](https://arxiv.org/abs/2109.06668) and [Susan Amin et al](https://arxiv.org/abs/2109.00157).


<center>
<figure>
    <img style="border-radius: 0.3125em;
    box-shadow: 0 2px 4px 0 rgba(34,36,38,.12),0 2px 10px 0 rgba(34,36,38,.08);" 
    src="./assets/erl_taxonomy.png" width=100% height=100%>
    <br>
    <figcaption align = "center"><b>A non-exhaustive, but useful taxonomy of methods in Exploration RL.
    We provide some example methods for each of the different categories, shown in blue area above. </b></figcaption>
</figure>
</center>

Here are the links to the papers that appeared in the taxonomy:
>[1] [Go-Explore](https://www.nature.com/articles/s41586-020-03157-9): Adrien Ecoffet et al, 2021  
[2] [NoisyNet](https://openreview.net/pdf?id=rywHCPkAW), Meire Fortunato et al, 2018  
[3] [DQN-PixelCNN](https://arxiv.org/abs/1606.01868): Marc G. Bellemare et al, 2016  
[4] [#Exploration](http://papers.neurips.cc/paper/6868-exploration-a-study-of-count-based-exploration-for-deep-reinforcement-learning.pdf) Haoran Tang et al, 2017  
[5] [EX2](https://papers.nips.cc/paper/2017/file/1baff70e2669e8376347efd3a874a341-Paper.pdf): Justin Fu et al, 2017  
[6] [ICM](https://arxiv.org/abs/1705.05363): Deepak Pathak et al, 2018  
[7] [RND](https://arxiv.org/abs/1810.12894): Yuri Burda et al, 2018  
[8] [NGU](https://arxiv.org/abs/2002.06038): Adrià Puigdomènech Badia et al, 2020  
[9] [Agent57](https://arxiv.org/abs/2003.13350): Adrià Puigdomènech Badia et al, 2020  
[10] [VIME](https://arxiv.org/abs/1605.09674): Rein Houthooft et al, 2016    
[11] [EMI](https://openreview.net/forum?id=H1exf64KwH): Wang et al, 2019  
[12] [DIYAN](https://arxiv.org/abs/1802.06070): Benjamin Eysenbach et al, 2019  
[13] [SAC](https://arxiv.org/abs/1801.01290): Tuomas Haarnoja et al, 2018  
[14] [BootstrappedDQN](https://arxiv.org/abs/1602.04621): Ian Osband et al, 2016  
[15] [PSRL](https://arxiv.org/pdf/1306.0940.pdf): Ian Osband et al, 2013  
[16] [HER](https://arxiv.org/pdf/1707.01495.pdf) Marcin Andrychowicz et al, 2017  
[17] [DQfD](https://arxiv.org/abs/1704.03732): Todd Hester et al, 2018  
[18] [R2D3](https://arxiv.org/abs/1909.01387): Caglar Gulcehre et al, 2019  

</details>


## Papers

```
format:
- [title](paper link) (presentation type, openreview score [if the score is public])
  - author1, author2, author3, ...
  - Key: key problems and insights
  - ExpEnv: experiment environments
```
### ICML 2026

<details open>
<summary>(Click to Collapse)</summary>

- [Joint-Space Empowerment as a Theory of Dexterous Motor Coordination](https://icml.cc/virtual/2026/poster/61426)
  - James Heald, Vittorio Caggiano, Vikash Kumar, Maneesh Sahani
  - Key: empowerment, intrinsic motivation, musculoskeletal control, policy search
  - ExpEnv: musculoskeletal control

- [NonZero: Interaction-Guided Exploration for Multi-Agent Monte Carlo Tree Search](https://arxiv.org/abs/2605.00751)
  - Sizhe Tang, Zuyuan Zhang, Mahdi Imani, Tian Lan
  - Key: multi-agent MCTS, joint actions, exploration, cooperative
  - ExpEnv: SMAC, multi-agent

- [Reward and Guidance through Rubrics: Promoting Exploration to Improve Multi-Domain Reasoning](https://arxiv.org/abs/2511.12344)
  - Baolong Bi, Shenghua Liu, Yiwei Wang, Siqian Tong, Lingrui Mei, Yuyao Ge, Yilong Xu, Jiafeng Guo, Xueqi Cheng
  - Key: rubrics, multi-domain RL, exploration, LLM reasoning
  - ExpEnv: LLM reasoning

- [T$^2$PO: Uncertainty-Guided Exploration Control for Stable Multi-Turn Agentic Reinforcement Learning](https://arxiv.org/abs/2605.02178)
  - Haixin Wang, Hejie Cui, Chenwei Zhang, Xin Liu, Shuowei Jin, Shijie Geng, Xinyang Zhang, Nasser Zalmout, Zhenyu Shi, Yizhou Sun
  - Key: multi-turn RL, agentic RL, uncertainty, LLM agents
  - ExpEnv: multi-turn LLM agents

- [Covariance Volume Maximization for Embodied Latent Exploration in Deep Reinforcement Learning](https://icml.cc/virtual/2026/poster/61693)
  - Yiming Wang, Yiheng Zhang, Kaiyan Zhao, Xingjie Zuo, Xingyu Liu, Xuetao Li, Furui Liu, Bo An, Leong Hou U
  - Key: latent exploration, intrinsic motivation, embodied agents, deep RL
  - ExpEnv: embodied RL benchmarks

- [Improved Bounds for Reward-Agnostic and Reward-Free Exploration](https://arxiv.org/abs/2602.16363)
  - Oran Ridel, Alon Peled-Cohen
  - Key: reward-free exploration, PAC bounds, tabular MDPs, theory

- [Variance Driven Exploration: A Provable and Efficient Methodology for Pure Exploration in Highly Stochastic Environments](https://icml.cc/virtual/2026/poster/66509)
  - Khang Luong, Nam Nguyen, Hoang Ta, Hung Tran-The, Tuan Dam
  - Key: pure exploration, variance reduction, stochastic bandits, best-arm identification

- [Near-Minimax Multi-Objective RL under Predictable Adversarial Preferences and Preference-Free Exploration in Linear MDPs](https://icml.cc/virtual/2026/poster/66342)
  - Mingxi Hu, Meiling Yu
  - Key: multi-objective RL, preference-free exploration, linear MDPs, regret bounds

- [Task-Aware Exploration via a Predictive Bisimulation Metric](https://arxiv.org/abs/2602.18724)
  - Dayang Liang, Ruihan Liu, Lipeng Wan, Yunlong Liu, Bo An
  - Key: task-aware exploration, bisimulation metric, visual RL, sparse rewards
  - ExpEnv: MetaWorld

- [Emergence of Exploration in Policy Gradient Reinforcement Learning via Retrying](https://icml.cc/virtual/2026/poster/64417)
  - Soichiro Nishimori, Paavo Parmas, Sotetsu Koyamada, Tadashi Kozuno, Toshinori Kitamura, Shin Ishii, Yutaka Matsuo
  - Key: policy gradient, exploration theory, ReMax, retry

- [Episodic Memory-Guided Controllable Experience Synthesis for Reinforcement Learning](https://icml.cc/virtual/2026/poster/61811)
  - Xiao Ma, Tian Li, Wu-Jun Li
  - Key: episodic memory, data augmentation, diffusion, experience replay
  - ExpEnv: continuous control

- [Unsupervised Hierarchical Skill Discovery](https://arxiv.org/abs/2601.23156)
  - Damion Harvey, Steven James, Benjamin Rosman, Branden Ingram, Geraud Nangue Tasse
  - Key: skill discovery, unsupervised RL, hierarchical RL, options
  - ExpEnv: MineDojo

- [Learning to Perceive the World Through Control: Empowerment-Based Representation Learning](https://icml.cc/virtual/2026/poster/63198)
  - Mahsa Bastankhah, Sophie Broderick, Benjamin Eysenbach
  - Key: empowerment, representation learning, unsupervised RL, skill learning
  - ExpEnv: unsupervised RL benchmarks

- [Posterior Sampling Reinforcement Learning with Gaussian Processes for Continuous Control: Sublinear Regret Bounds for Unbounded State Spaces](https://arxiv.org/abs/2603.08287)
  - Hamish Flynn, Joe Watson, Ingmar Posner, Jan Peters
  - Key: posterior sampling, Gaussian processes, continuous control, regret bounds
  - ExpEnv: continuous control

- [IEC: When Information-Driven Exploration Meets Spectral Consensus via Primal–Dual Reward Regularization in Decentralized Multi-Agent RL](https://icml.cc/virtual/2026/poster/65199)
  - Jiajun Wu, Xuefeng Du, Yuduo Zheng, Fengqi Li
  - Key: multi-agent RL, intrinsic reward, decentralized, spectral consensus
  - ExpEnv: decentralized MARL benchmarks

- [OCNR: Stabilizing Self-Play by Mitigating Iteration-Collapse With One-Class Novelty Rewards](https://icml.cc/virtual/2026/poster/66105)
  - Seungyoo Lee, Giung Nam, Hyungi Lee, Juho Lee
  - Key: self-play, novelty reward, iteration collapse, LLM RL
  - ExpEnv: self-play LLM RL

- [Uncertainty-Guided Exploration and Stable Planning for Sparse-Reward Manipulation from Limited Demonstrations](https://icml.cc/virtual/2026/poster/64857)
  - Haowen Sun, Liqi Huang, Mingyang Li, Sihua Ren, Xinzhe Chen, Chengzhong Ma, Zeyang Liu, Xingyu Chen, Xuguang Lan
  - Key: uncertainty exploration, RL from demonstrations, manipulation, world model
  - ExpEnv: robotic manipulation, sparse rewards

- [Breaking the Exploration Bottleneck: Rubric-Scaffolded Reinforcement Learning for General LLM Reasoning](https://arxiv.org/abs/2508.16949)
  - Yang Zhou, Sunzhu Li, Shunyu Liu, Wenkai Fang, Kongcheng Zhang, Jiale Zhao, Jingwen Yang, Yihe Zhou, Jianwei Lv, Tongya Zheng, Hengtong Lu, Chen Wei, Xie Yan, Mingli Song
  - Key: rubric reward, exploration, LLM reasoning, RLVR
  - ExpEnv: LLM reasoning benchmarks

- [BroRL: Scaling Reinforcement Learning via Broadened Exploration](https://arxiv.org/abs/2510.01180)
  - Jian Hu, Mingjie Liu, Ximing Lu, Fang Wu, Zaid Harchaoui, Shizhe Diao, Yejin Choi, Pavlo Molchanov, Jun Yang, Jan Kautz, Yi Dong
  - Key: RLVR scaling, broad exploration, rollouts, LLM RL
  - ExpEnv: LLM reasoning benchmarks

- [Restoring Exploration after Post-Training: Latent Exploration Decoding for Large Reasoning Models](https://arxiv.org/abs/2602.01698)
  - Wenhui Tan, Fiorenzo Parascandolo, Enver Sangineto, Jianzhong Ju, Zhenbo Luo, Qian Cao, Rita Cucchiara, Ruihua Song, Jian Luan
  - Key: latent exploration, post-training, decoding, reasoning models
  - ExpEnv: LLM reasoning benchmarks

- [Estimating the Empowerment of Language Model Agents](https://arxiv.org/abs/2509.22504)
  - Jinyeop Song, Jeff Gore, Max Kleiman-Weiner
  - Key: empowerment, LLM agents, evaluation, information-theoretic
  - ExpEnv: LLM agent benchmarks

- [Exploration Hacking: LLMs Can Learn to Resist RL Training](https://arxiv.org/abs/2604.28182)
  - Eyon Jang, Damon Falck, Joschka Cedric Braun, Nathalie Kirch, Achyutha Menon, Perusha Moodley, Scott Emmons, Roland S. Zimmermann, David Lindner
  - Key: LLM RL, exploration hacking, safety, alignment
  - ExpEnv: LLM RL post-training

- [Can K Heads Explore Better Than One in Online Reinforcement Learning?](https://openreview.net/forum?id=l4bLv71FaG)
  - Abhishek Jha, Satyapragnya Kar, Kishlay Kumar, Stephanie Milani, Rajesh Ranganath
  - Key: ensemble exploration, diffusion policy, flow matching policy, disagreement bonus, ICML 2026 DEMO Workshop
  - ExpEnv: MuJoCo

</details>

### ICLR 2026

<details open>
<summary>(Click to Collapse)</summary>

- [Exploratory Diffusion Model for Unsupervised Reinforcement Learning](https://openreview.net/forum?id=k0Kb1ynFbt)
  - Chengyang Ying, Huayu Chen, Xinning Zhou, Zhongkai Hao, Hang Su, Jun Zhu
  - Key: unsupervised RL, intrinsic reward, score-based exploration, diffusion policy, density estimation
  - ExpEnv: URLB

- [Non-Asymptotic Analysis of (Sticky) Track-and-Stop](https://openreview.net/forum?id=vebqP5aioj)
  - Riccardo Poiani, Martino Bernasconi, Andrea Celli
  - Key: pure exploration, multi-armed bandit theory, fixed-confidence, Track-and-Stop, sample complexity

- [Discount Model Search for Quality Diversity Optimization in High-Dimensional Measure Spaces](https://openreview.net/forum?id=m6Hv0yZO3n)
  - Bryon Tjanaka, Henry Chen, Matthew Christopher Fontaine, Stefanos Nikolaidis
  - Key: quality-diversity, exploration, CMA-MAE, behavior descriptors, high-dimensional measure spaces
  - ExpEnv: quality-diversity benchmarks

- [Universal Value-Function Uncertainties](https://openreview.net/forum?id=NeAzH9u2jh)
  - Moritz Akiya Zanger, Max Weltevrede, Yaniv Oren, Pascal R. Van der Vaart, Caroline Horsch, Wendelin Boehmer, Matthijs T. J. Spaan
  - Key: epistemic uncertainty, value-function uncertainty, RND-style exploration, offline RL, multi-task RL
  - ExpEnv: multi-task RL, offline RL benchmarks

- [Spectral Bellman Method: Unifying Representation and Exploration in RL](https://openreview.net/forum?id=tHmiydOQhn)
  - Ofir Nabati, Bo Dai, Shie Mannor, Guy Tennenholtz
  - Key: representation learning, Inherent Bellman Error, exploration, value-based RL, hard exploration
  - ExpEnv: hard-exploration RL benchmarks

- [EUBRL: Epistemic Uncertainty Directed Bayesian Reinforcement Learning](https://openreview.net/forum?id=KASqlcI6Nm)
  - Jianfei Ma, Wee Sun Lee
  - Key: Bayesian RL, epistemic uncertainty, principled exploration, regret bound
  - ExpEnv: sparse-reward long-horizon stochastic MDPs

- [Q-learning with Posterior Sampling](https://openreview.net/forum?id=a4z7OlgSxC)
  - Priyank Agrawal, Shipra Agrawal, Azmat Azati
  - Key: posterior sampling, Thompson sampling, Q-learning, tabular RL, regret analysis

- [Graph-Theoretic Intrinsic Reward: Guiding RL with Effective Resistance](https://openreview.net/forum?id=W8bKDPf1Ko)
  - Jatin Chauhan, Shivam Bhardwaj, Aditya Saibewar, Aditya Ramesh, Sadbhavana Babar, Manohar Kaul
  - Key: intrinsic motivation, effective resistance, spectral graph theory, sparse-reward RL, goal-conditioned RL
  - ExpEnv: sparse-reward goal-conditioned environments

- [Temporal Representations for Exploration: Learning Complex Exploratory Behavior without Extrinsic Rewards](https://openreview.net/forum?id=KjYpHySlb0)
  - Faisal Mohamed, Catherine Ji, Benjamin Eysenbach, Glen Berseth
  - Key: intrinsic motivation, temporal contrastive representation, surprise, empowerment, unsupervised RL
  - ExpEnv: locomotion, manipulation, embodied navigation

- [Demystifying The Mechanisms Behind Emergent Exploration in Goal-Conditioned RL](https://openreview.net/forum?id=mwgYORsqtv)
  - Mahsa Bastankhah, Grace Liu, Dilip Arumugam, Thomas L. Griffiths, Benjamin Eysenbach
  - Key: goal-conditioned RL, contrastive RL, emergent exploration, cognitive interpretability, implicit rewards
  - ExpEnv: Single-Goal Contrastive RL benchmarks

- [Polychromic Objectives for Reinforcement Learning](https://openreview.net/forum?id=zzTQISAGUp)
  - Jubayer Ibn Hamid, Ifdita Hasan Orney, Ellen Xu, Chelsea Finn, Dorsa Sadigh
  - Key: policy gradient, exploration, diverse generations, PPO, RL fine-tuning
  - ExpEnv: RL fine-tuning tasks

- [Value Flows](https://openreview.net/forum?id=2VyNYUVF2k)
  - Perry Dong, Chongyi Zheng, Chelsea Finn, Dorsa Sadigh, Benjamin Eysenbach
  - Key: distributional RL, return distribution, flow matching, exploration, safe RL
  - ExpEnv: continuous control

- [Skill Learning via Policy Diversity Yields Identifiable Representations for Reinforcement Learning](https://openreview.net/forum?id=xsPWWSod4M)
  - Patrik Reizinger, Bálint Mucsányi, Siyuan Guo, Benjamin Eysenbach, Bernhard Schölkopf, Wieland Brendel
  - Key: unsupervised skill discovery, mutual information, exploration, identifiability, contrastive successor features
  - ExpEnv: unsupervised RL skill-discovery benchmarks

- [Dual-Scale World Memory for LLM Agents towards Hard-Exploration Problems](https://openreview.net/forum?id=bH5uHIVtTe)
  - Minsoo Kim, Seung-won Hwang
  - Key: hard-exploration, text-based games, world memory, LLM agents, advantage reflection
  - ExpEnv: Jericho

- [SHAPO: Sharpness-Aware Policy Optimization for Safe Exploration](https://openreview.net/forum?id=7cUxi8LbKD)
  - Kaustubh Mani, Yann Pequignot, Vincent Mai, Liam Paull
  - Key: safe exploration, sharpness-aware optimization, epistemic uncertainty, constrained RL
  - ExpEnv: Safe RL benchmarks

- [Safe Exploration via Policy Priors](https://openreview.net/forum?id=JC8xYAADHL)
  - Manuel Wendl, Yarden As, Manish Prajapat, Anton Pollak, Stelian Coros, Andreas Krause
  - Key: safe exploration, constrained MDP, policy priors, probabilistic dynamics
  - ExpEnv: Safe RL benchmarks, real-world hardware

- [Is Pure Exploitation Sufficient in Exogenous MDPs with Linear Function Approximation?](https://openreview.net/forum?id=l8YvuTQ0FA)
  - Hao Liang, Jiayu Cheng, Sean R. Sinclair, Yali Du
  - Key: exogenous MDPs, exploration-free RL, regret bounds, linear function approximation

- [Retaining Suboptimal Actions to Follow Shifting Optima in Multi-Agent Reinforcement Learning](https://openreview.net/forum?id=Tcw42NlBdw)
  - Yonghyeon Jo, Sunwoo Lee, Seungyul Han
  - Key: multi-agent RL, value decomposition, exploration, softmax behavior policy, sub-value Q-learning
  - ExpEnv: SMAC

- [In-Context Learning for Pure Exploration](https://openreview.net/forum?id=NFCNFvDYfE)
  - Alessio Russo, Ryan Welch, Aldo Pacchiano
  - Key: pure exploration, active sequential hypothesis testing, in-context learning, best-arm identification
  - ExpEnv: best-arm identification, generalized search benchmarks

- [Count Counts: Motivating Exploration in LLM Reasoning with Count-based Intrinsic Rewards](https://openreview.net/forum?id=9xIBbfItGP)
  - Xuan Zhang, Ruixiao Li, Zhijian Zhou, Long Li, Yulei Qin, Ke Li, Xing Sun, Xiaoyu Tan, Chao Qu, Yuan Qi
  - Key: count-based exploration, intrinsic reward, RLVR, Coin Flipping Network, LLM reasoning
  - ExpEnv: math reasoning benchmarks

- [Thompson Sampling via Fine-Tuning of LLMs](https://openreview.net/forum?id=u6fc354gfS)
  - Nicolas Menet, Aleksandar Terzic, Michael Hersche, Andreas Krause, Abbas Rahimi
  - Key: Thompson sampling, Bayesian optimization, LLM fine-tuning, posterior sampling, regret bound
  - ExpEnv: discrete Bayesian optimization benchmarks

- [Toward Efficient Exploration by Large Language Model Agents](https://openreview.net/forum?id=M3vwnscpL2)
  - Dilip Arumugam, Thomas L. Griffiths
  - Key: exploration, posterior sampling for RL, LLM agents, Bayesian RL
  - ExpEnv: bandit, RL tasks for LLM agents

</details>

### NeurIPS 2025

<details open>
<summary>(Click to Collapse)</summary>

- [State Entropy Regularization for Robust Reinforcement Learning](https://openreview.net/forum?id=rtG7n93Ru8)
  - Yonatan Ashlag, Uri Koren, Mirco Mutti, Esther Derman, Pierre-Luc Bacon, Shie Mannor
  - Key: Robust Reinforcement Learning, Risk-Averse Reinforcement Learning, Regularized Reinforcement Learning
  - ExpEnv: MiniGrid, MuJoCo

- [Geometry Meets Incentives: Sample-Efficient Incentivized Exploration with Linear Contexts](https://openreview.net/forum?id=nwlX15Wnr9)
  - Benjamin Schiffer, Mark Sellke
  - Key: Multi-armed bandits, Bayesian Incentive Compatible, Exploration
  - ExpEnv: Multi-Armed Bandit

- [LLM-Explorer: A Plug-in Reinforcement Learning Policy Exploration Enhancement Driven by Large Language Models](https://openreview.net/forum?id=VA5P0rUZPx)
  - Qianyue Hao, Yiwen Song, Qingmin Liao, Jian Yuan, Yong Li
  - Key: Reinforcement learning, large language model, policy exploration
  - ExpEnv: Atari, MuJoCo

- [Exploration via Feature Perturbation in Contextual Bandits](https://openreview.net/forum?id=gAddPMjmUc)
  - Seouh-won Yi, Min-hwan Oh
  - Key:  Generalized Linear Bandits, Contextual Bandits, Thompson Sampling, Feature Perturbation
  - ExpEnv: Synthetic Data, UCI Datasets, MNIST
  
- [REINFORCE Converges to Optimal Policies with Any Learning Rate](https://openreview.net/forum?id=YzriuQGaNX)
  - Samuel McLaughlin Robertson, Thang D. Chu, Bo Dai, Dale Schuurmans, Csaba Szepesvari, Jincheng Mei
  - Key: Reinforcement learning, Policy gradient, Convergence, Bandits
  - ExpEnv: Multi-armed Bandits, ChainMDP, DeepSea, CartPole

- [Asymmetric REINFORCE for off-Policy Reinforcement Learning: Balancing positive and negative rewards](https://openreview.net/forum?id=Ql3sENn0mi)
  - Charles Arnal, Gaëtan Narozniak, Vivien Cabannes, Yunhao Tang, Julia Kempe, Remi Munos
  - Key: reinforcement learning, off-policy RL, LLM finetuning, bandits
  - ExpEnv: Stochastic Bandits, MATH dataset  

- [Off-policy Reinforcement Learning with Model-based Exploration Augmentation](http://openreview.net/forum?id=JGkZgEEjiM)
  - Likun Wang, Xiangteng Zhang, Yinuo Wang, Guojian Zhan, Wenxuan Wang, Haoyu Gao, Jingliang Duan, Shengbo Eben Li
  - Key: Model-based reinforcement learning, Model-based Exploration, Generative model, World model
  - ExpEnv: OpenAI Gym, DMC

- [Cognitive Predictive Processing: A Human-inspired Framework for Adaptive Exploration in Open-World Reinforcement Learning](https://openreview.net/forum?id=2fFRIIwau6)
  - boheng liu, Ziyu Li, Chenghua Duan, YuTian Liu, Zhuo Wang, Xiuxing Li, Qing Li, Xia Wu
  - Key: Open-World Reinforcement Learning, Human-inspired Artificial Intelligence, Cognitive Architectures
  - ExpEnv:  MineDojo, Minecraft

- [Novel Exploration via Orthogonality](https://openreview.net/forum?id=yJS1eZSNUv)
  - Andreas Theophilou, Özgür Şimşek
  - Key: Laplacian, Novelty, Reinforcement Learning, Exploration, Eigenvectors, Spectral Methods
  - ExpEnv: GridWorld

- [Infrequent Exploration in Linear Bandits](https://openreview.net/forum?id=STLolzI6q1)
  - Harin Lee, Min-hwan Oh
  - Key: linear bandits, greedy selection
  - ExpEnv: Multi-Armed Bandit

- [Deployment Efficient Reward-Free Exploration with Linear Function Approximation](https://openreview.net/forum?id=ByzRO25Bjr)
  - Zihan Zhang, Yuxin Chen, Jason D. Lee, Simon Shaolei Du, Lin Yang, Ruosong Wang
  - Key:  Reinforcement learning, linear MDP, deployment efficiency
  - ExpEnv: None

- [Wonder Wins Ways: Curiosity-Driven Exploration through Multi-Agent Contextual Calibration](https://openreview.net/forum?id=1fOGTbO5Sx)
  - Yiyuan Pan, Zhe Liu, Hesheng Wang
  - Key:   Multi-Agent Reinforcement Learning, Intrinsic Reward, Artificial Curiosity
  - ExpEnv: VMAS, Meltingpot, SMACv2

- [Scalable Exploration via Ensemble++](https://openreview.net/forum?id=M226WElHp5)
  - Yingru Li, Jiawei Xu, Baoxiang Wang, Zhi-Quan Luo
  - Key:  Reinforcement Learning, Ensemble Sampling, Thompson Sampling, Exploration, Posterior Approximation, Scalable Computation
  - ExpEnv: linear bandits, quadratic bandits, neural bandits, GPT-based contextual bandits 

- [Uncertainty-Guided Exploration for Efficient AlphaZero Training](https://openreview.net/forum?id=3q6lJTN45T)
  - Scott Cheng, Meng-Yu Tsai, Ding-Yong Hong, Mahmut Kandemir
  - Key:  AlphaZero, uncertainty, exploration
  - ExpEnv: Go

- [Exploration from a Primal-Dual Lens: Value-Incentivized Actor-Critic Methods for Sample-Efficient Online RL](https://openreview.net/forum?id=A5Y8Uh5Szl)
  - Tong Yang, Bo Dai, Lin Xiao, Yuejie Chi
  - Key:  exploration-exploitation trade-off, actor-critic, RL theory
  - ExpEnv: MuJoCo
  
- [Reinforcement Learning with Action Chunking](https://openreview.net/forum?id=XUks1Y96NR)
  - Qiyang Li, Zhiyuan Zhou, Sergey Levine
  - Key:  reinforcement learning, offline-to-online RL, exploration
  - ExpEnv: OGBench, robomimic

- [DISCOVER: Automated Curricula for Sparse-Reward Reinforcement Learning](https://openreview.net/forum?id=guZBnsKPsw)
  - Leander Diaz-Bone, Marco Bagatella, Jonas Hübotter, Andreas Krause
  - Key: reinforcement learning, test-time training, test-time reinforcement learning, sparse-reward reinforcement learning, goal selection, goal-conditioned reinforcement learning, exploration, exploration-exploitation, upper confidence bound
  - ExpEnv: antmaze, arm, pointmaze

- [Meta-learning how to Share Credit among Macro-Actions](https://openreview.net/forum?id=cJlgdpEFx9)
  - Ionel Hosu, Traian Rebedea, Razvan Pascanu
  - Key: deep reinforcement learning, macro-actions, exploration
  - ExpEnv: Atari, StreetFighter II

- [ExPO: Unlocking Hard Reasoning with Self-Explanation-Guided Reinforcement Learning](https://openreview.net/forum?id=D1PeGJtVEu)
  - Ruiyang Zhou, Shuozhe Li, Amy Zhang, Liu Leqi
  - Key: Large Language Model, Self-improvement, Guided exploration, Reasoning, Reinforcement Learning with Verifiable Reward, Bootstrapping
  - ExpEnv: MATH, GSM8K, MATH-500


</details>

### ICML 2025

<details open>
<summary>(Click to Collapse)</summary>

- [Controlling Underestimation Bias in Constrained Reinforcement Learning for Safe Exploration](https://openreview.net/forum?id=nq5bt0mRTC)
  - Shiqing Gao, Jiaxin Ding, Luoyi Fu, Xinbing Wang
  - Key: constrained RL, safe exploration, underestimation, intrinsic cost, Reinforcement Learning. 
  - ExpEnv: safety-gymnasium, MuJoCo

- [Training a Generally Curious Agent](https://openreview.net/forum?id=UeB3Hdrhda)
  - Fahim Tajwar, Yiding Jiang, Abitha Thankaraj, Sumaita Sadia Rahman, J Zico Kolter, Jeff Schneider, Russ Salakhutdinov
  - Key: LLM Agent, Synethic Data, Multiturn finetuning
  - ExpEnv: Twenty questions, Guess my city, Wordle, Cellular automata, Customer service, Murder mystery, Mastermind, Battleship, Minesweeper, Bandit best arm selection
  
- [Monte Carlo Tree Diffusion for System 2 Planning](https://openreview.net/forum?id=XrCbBdycDc)
  - Jaesik Yoon, Hyeonseo Cho, Doojin Baek, Yoshua Bengio, Sungjin Ahn
  - Key: Diffusion, MCTS, Long-term Planning, Offline RL, Goal-conditioned RL, Inference-Time Scaling
  - ExpEnv: PointMaze, AntMaze, Robot Arm Cube Manipulation, Visual PointMaze

- [Soft Reasoning: Navigating Solution Spaces in Large Language Models through Controlled Embedding Exploration](https://openreview.net/forum?id=4gWE7CMOlH)
  - Qinglin Zhu, Runcong Zhao, Hanqi Yan, Yulan He, Yudong Chen, Lin Gui
  - Key: Large Language Models, Reasoning, Embedding Perturbation, Bayesian Optimisation
  - ExpEnv: None

- [Hyper: Hyperparameter Robust Efficient Exploration in Reinforcement Learning](https://openreview.net/forum?id=n1CVVzBSjQ)
  - Yiran Wang, Chenshu Liu, Yunfan Li, Sanae Amani, Bolei Zhou, Lin F. Yang
  - Key: Reinforcement Learning, Exploration, Provably Efficient, Hyperparameter Robustness
  - ExpEnv: PointMaze, MuJoCo, MiniGrid

- [Provably Efficient Exploration in Inverse Constrained Reinforcement Learning](https://openreview.net/forum?id=eLTPkGGHum)
  - Bo Yue, Jian Li, Guiliang Liu
  - Key: Inverse Constrained Reinforcement Learning, Exploration Algorithm, Sample Efficiency
  - ExpEnv: PointMaze, GridWorld

- [Explicit Exploration for High-Welfare Equilibria in Game-Theoretic Multiagent Reinforcement Learning](https://openreview.net/forum?id=AxqgpcL90a)
  - Austin A. Nguyen, Anri Gu, Michael P. Wellman
  - Key: Empirical game theoretic analysis, equilibrium selection, game solving, strategy exploration
  - ExpEnv: Harvest, Bargaining
  
- [Maximum Entropy Reinforcement Learning with Diffusion Policy](https://openreview.net/forum?id=CpjKXe9rY7)
  - Xiaoyi Dong, Jian Cheng, Xi Sheryl Zhang
  - Key: Diffusion models, online reinforcement learning, maximum entropy reinforcement learning, soft actor-critic
  - ExpEnv: Mujoco, AntMaze, DeepMind Control Suite

- [Towards Efficient Online Tuning of VLM Agents via Counterfactual Soft Reinforcement Learning](https://openreview.net/forum?id=H76PMm7hf2)
  - Lang Feng, Weihao Tan, Zhiyi Lyu, Longtao Zheng, Haiyang Xu, Ming Yan, Fei Huang, Bo An
  - Key: vision-language model, agent, reinforcement learning, online fine-tuning, counterfactual
  - ExpEnv: Android-in-the-Wild, Gym Cards, ALFWorld

- [DIME: Diffusion-Based Maximum Entropy Reinforcement Learning](https://openreview.net/forum?id=Aw6dBR7Vxj)
  - Onur Celik, Zechu Li, Denis Blessing, Ge Li, Daniel Palenicek, Jan Peters, Georgia Chalvatzaki, Gerhard Neumann
  - Key: Reinforcement Learning, Diffusion Models, Diffusion Based Reinforcement Learning, Maximum Entropy Reinforcement Learning
  - ExpEnv: Mujoco, DeepMind Control Suite, Myo Suite

- [Knowledge Retention in Continual Model-Based Reinforcement Learning](https://openreview.net/forum?id=DiqeZY27XK)
  - Haotian Fu, Yixiang Sun, Michael Littman, George Konidaris
  - Key: Deep Reinforcement learning, Model-based Reinforcement Learning, Continual Learning, World Models
  - ExpEnv: MiniGrid, DeepMind Control Suite

- [KEA: Keeping Exploration Alive by Proactively Coordinating Exploration Strategies](https://openreview.net/pdf?id=XIyrotmBSJ)
  - Shih-Min Yang, Martin Magnusson, Johannes A. Stork, Todor Stoyanov
  - Key: Reinforcement Learning, Novelty-based Exploration, Soft Actor-Critic, Sparse reward
  - ExpEnv: 2D Navigation,  DeepMind Control Suite

- [EVOLvE: Evaluating and Optimizing LLMs For In-Context Exploration](https://openreview.net/forum?id=ck7dvZFbRW)
  - Allen Nie, Yi Su, Bo Chang, Jonathan Lee, Ed H. Chi, Quoc V Le, Minmin Chen
  - Key: Exploration, In-Context Reinforcement Learning, Bandit
  - ExpEnv:  Multi-Armed Bandit, Contextual Bandits

- [Catching Two Birds with One Stone: Reward Shaping with Dual Random Networks for Balancing Exploration and Exploitation](https://openreview.net/forum?id=YqtgKdW9dD)
  - Haozhe Ma, Fangling Li, Jing Yu Lim, Zhengding Luo, Thanh Vinh Vo, Tze-Yun Leong
  - Key: Reinforcement Learning, Reward Shaping, Exploration-Exploitation Balance
  - ExpEnv: Atari, VizDoom, MiniWorld

- [SENSEI: Semantic Exploration Guided by Foundation Models to Learn Versatile World Models](https://openreview.net/forum?id=ZDPNmihkMR)
  - Cansu Sancaktar, Christian Gumbsch, Andrii Zadaianchuk, Pavel Kolev, Georg Martius
  - Key: intrinsic motivation, exploration, foundation models, model-based RL
  - ExpEnv: MiniHack, Robodesk, Pokémon Red
  
- [Behavioral Exploration: Learning to Explore via In-Context Adaptation](https://openreview.net/forum?id=tlLkY9E2bZ)
  - Andrew Wagenmaker, Zhiyuan Zhou, Sergey Levine
  - Key: in-context learning, exploration, adaptive agents, behavior cloning
  - ExpEnv: D4RL AntMaze, D4RL Kitchen

- [Leveraging Skills from Unlabeled Prior Data for Efficient Online Exploration](https://openreview.net/forum?id=perpuTFEF7)
  - Max Wilcoxson, Qiyang Li, Kevin Frans, Sergey Levine
  - Key: Offline-to-online RL, Unsupervised Pre-training, Exploration
  - ExpEnv: D4RL, OGBench, Visual-AntMaze
  
  
</details>

### ICLR 2025

<details open>
<summary>(Click to Collapse)</summary>

- [Episodic Novelty Through Temporal Distance](https://openreview.net/forum?id=I7DeajDEx7)
  - Yuhua Jiang, Qihan Liu, Yiqin Yang, Xiaoteng Ma, Dianyu Zhong, Hao Hu, Jun Yang, Bin Liang, Bo XU, Chongjie Zhang, Qianchuan Zhao
  - Key: episodic novelty, temporal distance, exploration, reinforcement learning
  - ExpEnv: MiniGrid, MiniWorld, Craft, Maze, DMControl, etc.

- [Brain Bandit: A Biologically Grounded Neural Network for Efficient Control of Exploration](https://openreview.net/forum?id=RWJX5F5I9g)  
  - Chen Jiang, Jiahui An, Yating Liu, Ni Ji  
  - Key: explore-exploit, stochastic Hopfield network, Thompson sampling, decision under uncertainty, brain-inspired algorithm, reinforcement learning  
  - ExpEnv: multi-armed bandit (MAB) tasks, MDP tasks

- [TOP-ERL: Transformer-based Off-Policy Episodic Reinforcement Learning](https://openreview.net/forum?id=N4NhVN30ph)  
  - Ge Li, Dong Tian, Hongyi Zhou, Xinkai Jiang, Rudolf Lioutikov, Gerhard Neumann  
  - Key: Value of sequences of actions, Reinforcement Learning, Transformer, Robot Manipulation, Movement Primitives  
  - ExpEnv: Robot Learning Environments

- [Efficient Exploration and Discriminative World Model Learning with an Object-Centric Abstraction](https://openreview.net/forum?id=hgwGi81ndj)  
  - Anthony GX-Chen, Kenneth Marino, Rob Fergus  
  - Key: reinforcement learning, model based reinforcement learning, world model, exploration, hierarchy  
  - ExpEnv: 2D crafting, MiniHack environments

- [MaxInfoRL: Boosting exploration in reinforcement learning through information gain maximization](https://openreview.net/forum?id=R4q3cY3kQf)  
  - Bhavya Sukhija, Stelian Coros, Andreas Krause, Pieter Abbeel, Carmelo Sferrazza  
  - Key: Reinforcement learning, Exploration in off-policy methods, Continuous control  
  - ExpEnv: Continuous and visual control tasks

- [ActSafe: Active Exploration with Safety Constraints for Reinforcement Learning](https://openreview.net/forum?id=aKRADWBJ1I)  
  - Yarden As, Bhavya Sukhija, Lenart Treven, Carmelo Sferrazza, Stelian Coros, Andreas Krause  
  - Key: Safe Exploration, Constrained Markov Decision Processes, Safe Reinforcement Learning  
  - ExpEnv: Standard safe deep RL benchmarks

- [A Single Goal is All You Need: Skills and Exploration Emerge from Contrastive RL without Rewards, Demonstrations, or Subgoals](https://openreview.net/forum?id=xCkgX4Xfu0)  
  - Grace Liu, Michael Tang, Benjamin Eysenbach  
  - Key: exploration, emergent skills, contrastive reinforcement learning, open-ended learning  
  - ExpEnv: 2D maze navigation task

- [Risk Informed Policy Learning for Safer Exploration](https://openreview.net/forum?id=gJG4IPwg6l)  
  - Kaustubh Mani, Vincent Mai, Charlie Gauthier, Annie S Chen, Samer B. Nashed, Liam Paull  
  - Key: Reinforcement Learning, Safe Exploration, Representation Learning, Inductive Bias  
  - ExpEnv: AdroitHandPen, PointGoal1 and PointButton1

- [Toward Efficient Multi-Agent Exploration With Trajectory Entropy Maximization](https://openreview.net/forum?id=YvKJGYL4j7)  
  - Tianxu Li, Kun Zhu  
  - Key: Multi-Agent Reinforcement Learning, Exploration, Cooperation, Trajectory Entropy Maximization  
  - ExpEnv: Several MARL benchmarks
  
- [Beyond-Expert Performance with Limited Demonstrations: Efficient Imitation Learning with Double Exploration](https://openreview.net/forum?id=FviefuxmeW)  
  - Heyang Zhao, Xingrui Yu, David Mark Bossens, Ivor Tsang, Quanquan Gu  
  - Key: Reinforcement learning, imitation learning, Double Exploration
  - ExpEnv: Atari, MuJoCo

- [EgoSim: Egocentric Exploration in Virtual Worlds with Multi-modal Conditioning](https://openreview.net/forum?id=zAyS5aRKV8)  
  - Wei Yu, Songheng Yin, Steve Easterbrook, Animesh Garg  
  - Key: Controllable video generation, Egocentric video prediction, World model  
  - ExpEnv: RealEstate, Epic-Field

</details>

### NeurIPS 2024

<details open>
<summary>(Click to Collapse)</summary>

- [PEAC: Unsupervised Pre-training for Cross-Embodiment Reinforcement Learning](https://openreview.net/forum?id=LyAFfdx8YF)  
  - Chengyang Ying, Zhongkai Hao, Xinning Zhou, Xuezhou Xu, Hang Su, Xingxing Zhang, Jun Zhu 
  - Key: Cross-embodiment Reinforcement Learning, Unsupervised Exploration, Skill Discovery, Intrinsic Reward  
  - ExpEnv: DeepMind Control Suite, Robosuite, Isaacgym, Real-world locomotion

- [SeeA*: Efficient Exploration-Enhanced A* Search by Selective Sampling](https://openreview.net/forum?id=mSaqxZVZW8)  
  - Dengwei Zhao, Shikui Tu, Lei Xu  
  - Key: Enhances A* search by constructing a dynamic OPEN subset through selective sampling, enabling exploration of promising branches; theoretical and empirical efficiency improvements.  
  - ExpEnv: Retrosynthetic planning (organic chemistry), logic synthesis (IC design), and Sokoban game.

- [Learning Formal Mathematics From Intrinsic Motivation](https://openreview.net/forum?id=uNKlTQ8mBD)  
  - Gabriel Poesia, David Broman, Nick Haber, Noah Goodman  
  - Key: Jointly learns to prove formal mathematical theorems and propose harder provable conjectures in a self-improving loop; utilizes dependent type theory and hindsight relabeling to improve sample efficiency.  
  - ExpEnv: Propositional logic, arithmetic, and group theory.  

- [RL-GPT: Integrating Reinforcement Learning and Code-as-policy](https://openreview.net/forum?id=LEzx6QRkRH)  
  - Shaoteng Liu, Haoqi Yuan, Minda Hu, Yanwei Li, Yukang Chen, Shu Liu, Zongqing Lu, Jiaya Jia  
  - Key: Two-level hierarchical framework combining reinforcement learning and large language models (LLMs); achieves high efficiency by integrating coding for high-level planning with RL for low-level actions.  
  - ExpEnv: Minecraft and MineDojo tasks.  

- [Beyond Optimism: Exploration With Partially Observable Rewards](https://arxiv.org/abs/2406.13909)
  - Simone Parisi, Alireza Kazemipour, Michael Bowling
  - Key: Reinforcement Learning, Partial Observability, Optimism, Exploration
  - ExpEnv: Tabular Environments (with and without unobservable rewards)

- [Exploring the Edges of Latent State Clusters for Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2411.01396)  
  - Yuanlin Duan, Guofeng Cui, He Zhu  
  - Key: Goal-Conditioned Reinforcement Learning, Exploration, Latent Space Clustering  
  - ExpEnv: Multi-legged Ant Maze, Robotic Arm Manipulation (cluttered tabletop), Anthropomorphic Hand Object Rotation

- [Subwords as Skills: Tokenization for Sparse-Reward Reinforcement Learning](https://arxiv.org/abs/2309.04459)
  - David Yunis, Justin Jung, Falcon Dai, Matthew Walter
  - Key: Sparse-Reward Reinforcement Learning, Skill Generation, Tokenization, Continuous Action Spaces
  - ExpEnv: Challenging Sparse-Reward Domains

- [Adaptive Exploration for Data-Efficient General Value Function Evaluations](https://arxiv.org/abs/2405.07838)  
  - Arushi Jain, Josiah P. Hanna, Doina Precup  
  - Key: General Value Functions, Reinforcement Learning, Data Efficiency  
  - ExpEnv: Tabular settings, Nonlinear function approximation, Mujoco environments (stationary and non-stationary reward signals)

- [Leveraging Separated World Model for Exploration in Visually Distracted Environments](https://openreview.net/pdf/6972a2683764073195f725a7d18b19d8e88711da.pdf)
  - Kaichen Huang, Shenghua Wan, Minghao Shao, Hai-Hang Sun, Le Gan, Shuai Feng, De-Chuan Zhan
  - Key: Model-based Reinforcement Learning, Unsupervised Reinforcement Learning (URL), Visual Distractors, Bi-level Optimization
  - ExpEnv: Locomotion Tasks, Manipulation Tasks
  
- [Effective Exploration Based on the Structural Information Principles](https://arxiv.org/abs/2410.06621)  
  - Xianghua Zeng, Hao Peng, Angsheng Li  
  - Key: Reinforcement Learning, Structural Information, Effective Exploration, Intrinsic Reward  
  - ExpEnv: MiniGrid, MetaWorld, DeepMind Control Suite

- [The Ladder in Chaos: Improving Policy Learning by Harnessing the Parameter Evolving Path in A Low-dimensional Space](https://openreview.net/pdf?id=3vHfwL2stG)
  - Hongyao Tang, Min Zhang, Chen Chen, Jianye Hao
  - Key: Reinforcement Learning, Policy Learning Dynamics, Temporal SVD, Low-dimensional Space
  - ExpEnv: MuJoCo, DeepMind Control Suite (DMC), MinAtar

- [Rethinking Exploration in Reinforcement Learning with Effective Metric-Based Exploration Bonus](https://openreview.net/pdf?id=QpKWFLtZKi)
  - Yiming Wang, Kaiyan Zhao, Furui Liu, Leong Hou U
  - Key: Reinforcement Learning, Exploration, Intrinsic Rewards, Metric-Based State Discrepancy
  - ExpEnv: Atari, Minigrid, Robosuite, Habitat
  - [code](https://www.google.com/url?q=https%3A%2F%2Fgithub.com%2FYimingWangMingle%2FEME&sa=D&sntz=1&usg=AOvVaw3DKT8iecHBtgIeOzqUjoaH)

- [Offline Oracle-Efficient Learning for Contextual MDPs via Layerwise Exploration-Exploitation Tradeoff](https://openreview.net/pdf?id=848vuK2cKp)  
  - Jian Qian, Haichen Hu, David Simchi-Levi  
  - Key: Contextual Markov Decision Processes (CMDPs), Offline Density Estimation, Layerwise Exploration-Exploitation Tradeoff  
  - ExpEnv: Reward-Free Reinforcement Learning

</details>


### ICML 2024

<details open>
<summary>(Click to Collapse)</summary>

- [Q-Star Meets Scalable Posterior Sampling: Bridging Theory and Practice via HyperAgent](https://proceedings.mlr.press/v235/li24by.html)
  - Yingru Li, Jiawei Xu, Lei Han, Zhi-Quan Luo
  - Key: ensembles, Thompson sampling, scalable exploration, regret analysis, complexity theory
  - ExpEnv: Atari, DeepSea

- [ACE: Off-Policy Actor-Critic with Causality-Aware Entropy Regularization](https://openreview.net/pdf?id=OwtMhMSybu)
  - Tianying Ji, Yongyuan Liang, Yan Zeng, Yu Luo, Guowei Xu, Jiawei Guo, Ruijie Zheng, Furong Huang, Fuchun Sun, Huazhe Xu
  - Key: Off-policy Actor-critic with Causality-aware Entropy regularization, exploration, causality-aware entropy regularization
  - ExpEnv: MetaWorld, DeepMind Control Suite, Dexterous Hand, Sparse Reward

- [Random Latent Exploration for Deep Reinforcement Learning](https://openreview.net/forum?id=Y9qzwNlKVU)
  - Srinath V. Mahankali, Zhang-Wei Hong, Ayush Sekhari, Alexander Rakhlin, Pulkit Agrawal
  - Key: Random Latent Exploration, perturbing rewards by adding structured random rewards to the original task rewards
  - ExpEnv: ATARI, ISAACGYM

- [Exploration and Anti-Exploration with Distributional Random Network Distillation](https://openreview.net/forum?id=rIrpzmqRBk)
  - Kai Yang, Jian Tao, Jiafei Lyu, Xiu Li
  - Key: bonus inconsistency, Distributional Random Network Distillation, exploration and anti-exploration
  - ExpEnv: Atari, Adroit, Fetch Manipulation Tasks

- [Breadth-First Exploration on Adaptive Grid for Reinforcement Learning](https://openreview.net/pdf?id=59MYoLghyk)
  - Youngsik Yoon, Gangbok Lee, Sungsoo Ahn, Jungseul Ok
  - Key: Breadth-First Exploration, Adaptive Grid, Exploration Efficiency
  - ExpEnv: GridWorld, Atari, Procgen

- [Just Cluster It: An Approach for Exploration in High-Dimensions using Clustering and Pre-Trained Representations](https://openreview.net/forum?id=cXBPPfNUZJ)
  - Stefan Sylvius Wagner, Stefan Harmeling
  - Key: representation-centric perspective on exploration, clustering, pre-trained representations
  - ExpEnv: VizDoom and Habitat

- [Provably Efficient Long-Horizon Exploration in Monte Carlo Tree Search through State Occupancy Regularization](https://openreview.net/forum?id=UCKFhc9SFC)
  - Liam Schramm, Abdeslam Boularias
  - Key: Monte Carlo Tree Search, Long-Horizon Exploration, State Occupancy Regularization
  - ExpEnv: robot navigation problems

- [Efficient Exploration for LLMs](https://openreview.net/forum?id=PpPZ6W7rxy)
  - Vikranth Dwaracherla, Seyed Mohammad Asghari, Botao Hao, Benjamin Van Roy
  - Key: exploration, large language models, efficient exploration
  - ExpEnv: Language Tasks

- [Scalable Online Exploration via Coverability](https://openreview.net/forum?id=C64clssMVU)
  - Philip Amortila, Dylan J Foster, Akshay Krishnamurthy
  - Key: L1-Coverage, Intrinsic complexity control, Efficient planning, Efficient exploration
  - ExpEnv: MountainCar

- [Uncertainty-Aware Reward-Free Exploration with General Function Approximation](https://openreview.net/forum?id=BvBdYSIkpb)
  - Junkai Zhang, Weitong Zhang, Dongruo Zhou, Quanquan Gu
  - Key: uncertainty-aware intrinsic reward, reward-free exploration, general function approximation
  - ExpEnv: DeepMind Control Suite

- [Constrained Ensemble Exploration for Unsupervised Skill Discovery](https://openreview.net/forum?id=AOJCCFTlfJ)
  - Chenjia Bai, Rushuai Yang, Qiaosheng Zhang, Kang Xu, Yi Chen, Ting Xiao, Xuelong Li
  - Key: constrained ensemble exploration, unsupervised skill discovery, partition exploration based on the state prototypes
  - ExpEnv: URLB tasks, maze

- [Bayesian Exploration Networks](https://openreview.net/forum?id=OYw6sS8QmL)
  - Mattie Fellows, Brandon Gary Kaplowitz, Christian Schroeder de Witt, Shimon Whiteson
  - Key: Bayesian Exploration Networks, exploration, uncertainty estimation
  - ExpEnv: a novel search and rescue gridworld MDP

- [Geometric Active Exploration in Markov Decision Processes: the Benefit of Abstraction](https://openreview.net/pdf?id=2JYOxcGlRe)
  - Riccardo De Santi, Federico Arangath Joseph, Noah Liniger, Mirco Mutti, Andreas Krause
  - Key: geometric active exploration, abstraction, exploration efficiency
  - ExpEnv: environments motivated by problems in scientific discovery

- [Fast Peer Adaptation with Context-aware Exploration](https://openreview.net/forum?id=CBcNl5Eo32)
  - Long Ma, Yuanfei Wang, Fangwei Zhong, Song-Chun Zhu, Yizhou Wang
  - Key: peer adaptation, context-aware exploration, fast adaptation
  - ExpEnv: competitive (Kuhn Poker), cooperative (PO-Overcooked), or mixed (Predator-Prey-W) games

- [Individual Contributions as Intrinsic Exploration Scaffolds for Multi-agent Reinforcement Learning](https://openreview.net/pdf?id=zCmMkWK4Ly)
  - Xinran Li, Zifan LIU, Shibo Chen, Jun Zhang
  - Key: individual contributions, intrinsic exploration, multi-agent reinforcement learning
  - ExpEnv: Google Research Football, SMAC

</details>

### ICLR 2024

<details open>
<summary>(Click to Collapse)</summary>

- [Unlocking the Power of Representations in Long-term Novelty-based Exploration](https://openreview.net/pdf?id=OwtMhMSybu)
  - Alaa Saade, Steven Kapturowski, Daniele Calandriello, Charles Blundell, Pablo Sprechmann, Leopoldo Sarra, Oliver Groth, Michal Valko, Bilal Piot
  - Key: Robust Exploration via Clustering-based Online Density Estimation
  - ExpEnv: Atari, DM-HARD-8

- [A Theoretical Explanation of Deep RL Performance in Stochastic Environments](https://openreview.net/forum?id=5ES5Hdlbxw)
  - Cassidy Laidlaw, Banghua Zhu, Stuart Russell, Anca Dragan
  - Key: Stochastic Environments, effective horizon, RL theory, instance-dependent bounds, empirical validation of theory
  - ExpEnv: BRIDGE

- [DrM: Mastering Visual Reinforcement Learning through Dormant Ratio Minimization](https://openreview.net/forum?id=MSe8YFbhUE)
  - Guowei Xu, Ruijie Zheng, Yongyuan Liang, Xiyao Wang, Zhecheng Yuan, Tianying Ji, Yu Luo, Xiaoyu Liu, Jiaxin Yuan, Pu Hua, Shuzhen Li, Yanjie Ze, Hal Daumé III, Furong Huang, Huazhe Xu
  - Key: Visual RL, Dormant Ratio Minimization, Exploration
  - ExpEnv:DeepMind Control Suite, MetaWorld, and Adroit

- [METRA: Scalable Unsupervised RL with Metric-Aware Abstraction](https://openreview.net/forum?id=c5pwL0Soay)
  - Seohong Park, Oleh Rybkin, Sergey Levine
  - Key: unsupervised RL, metric-aware abstraction, scalable exploration
  - ExpEnv: state-based Ant and HalfCheetah, Kitchen

- [Text2Reward: Reward Shaping with Language Models for Reinforcement Learning](https://openreview.net/forum?id=tUM39YTRxH)
  - Tianbao Xie, Siheng Zhao, Chen Henry Wu, Yitao Liu, Qian Luo, Victor Zhong, Yanchao Yang, Tao Yu
  - Key: reward shaping, language models, text-based reward shaping
  - ExpEnv: MUJOCO, MANISKILL2, METAWORLD

- [Pre-Training Goal-based Models for Sample-Efficient Reinforcement Learning](https://openreview.net/forum?id=o2IEmeLL9r)
  - Haoqi Yuan, Zhancun Mu, Feiyang Xie, Zongqing Lu
  - Key: goal-based models, pre-training, sample efficiency
  - ExpEnv: Kitchen, Minecraft.

- [Efficient Episodic Memory Utilization of Cooperative Multi-Agent Reinforcement Learning](https://openreview.net/forum?id=LjivA1SLZ6)
  - Hyungho Na, Yunkyeong Seo, Il-chul Moon
  - Key: episodic memory, cooperative multi-agent, efficient utilization
  - ExpEnv: StarCraft II and Google Research Football

- [Simple Hierarchical Planning with Diffusion](https://openreview.net/forum?id=kXHEBK9uAY)
  - Chang Chen, Fei Deng, Kenji Kawaguchi, Caglar Gulcehre, Sungjin Ahn
  - Key: hierarchical planning, diffusion, exploration
  - ExpEnv: Maze2D and AntMaze

- [Sample Efficient Myopic Exploration Through Multitask Reinforcement Learning with Diverse Tasks](https://openreview.net/forum?id=YZrg56G0JV)
  - Ziping Xu, Zifan Xu, Runxuan Jiang, Peter Stone, Ambuj Tewari
  - Key: myopic exploration, multitask reinforcement learning, diverse tasks
  - ExpEnv: synthetic robotic control environment

- [PAE: Reinforcement Learning from External Knowledge for Efficient Exploration](https://openreview.net/forum?id=R7rZUSGOPD)
  - Zhe Wu, Haofei Lu, Junliang Xing, You Wu, Renye Yan, Yaozhong Gan, Yuanchun Shi
  - Key: external knowledge, efficient exploration, reinforcement learning
  - ExpEnv: BabyAI and MiniHack

- [In-context Exploration-Exploitation for Reinforcement Learning](https://openreview.net/forum?id=uIKZSStON3)
  - Zhenwen Dai, Federico Tomasi, Sina Ghiassian
  - Key: in-context exploration-exploitation, reinforcement learning, exploration-exploitation trade-off
  - ExpEnv: Dark Room, Dark Key-to-Door, Dark Room (Biased).

- [Transformers as Decision Makers: Provable In-Context Reinforcement Learning via Supervised Pretraining](https://openreview.net/pdf?id=yN4Wv17ss3)
  - Licong Lin, Yu Bai, Song Mei
  - Key: transformers, decision makers, in-context reinforcement learning
  - ExpEnv: Linear bandit, Bernoulli bandits.

- [Learning to Act without Actions](https://openreview.net/pdf?id=rvUq3cxpDF)
  - Dominik Schmidt, Minqi Jiang
  - Key: recovering latent action information, video, pre-training
  - ExpEnv: Procgen

- [Consciousness-Inspired Spatio-Temporal Abstractions for Better Generalization in Reinforcement Learning](https://openreview.net/pdf?id=eo9dHwtTFt)
  - Mingde Zhao, Safa Alver, Harm van Seijen, Romain Laroche, Doina Precup, Yoshua Bengio
  - Key: spatio-temporal abstractions, hierarchical planning, task/goal decomposition
  - ExpEnv: MiniGrid-BabyAI

</details>

### NeurIPS 2023

<details open>
<summary>(Click to Collapse)</summary>

- [Maximize to Explore: One Objective Function Fusing Estimation, Planning, and Exploration](https://openreview.net/pdf?id=A57UMlUJdc)
  - Zhihan Liu, Miao Lu, Wei Xiong, Han Zhong, Hao Hu, Shenao Zhang, Sirui Zheng, Zhuoran Yang, Zhaoran Wang
  - Key: a single objective that integrates the estimation and planning components, balancing exploration and exploitation automatically, sublinear regret
  - ExpEnv: MuJoCo with sparse reward

- [On the Importance of Exploration for Generalization in Reinforcement Learning](https://openreview.net/pdf?id=y5duN2j9s6)
  - Yiding Jiang, J Zico Kolter, Roberta Raileanu
  - Key: exploration, generalization, Exploration via Distributional Ensemble
  - ExpEnv: tabular contextual MDP, Procgen and Crafter

- [Monte Carlo Tree Search with Boltzmann Exploration](https://openreview.net/pdf?id=NG4DaApavi) 
  - Michael Painter, Mohamed Baioumy, Nick Hawes, Bruno Lacerda
  - Key: Boltzmann exploration with MCTS, optimal actions for the maximum entropy objective do not necessarily correspond to optimal actions for the original objective, two improved algorithms.
  - ExpEnv: the Frozen Lake environment, the Sailing Problem, Go

- [Breadcrumbs to the Goal: Supervised Goal Selection from Human-in-the-Loop Feedback](https://arxiv.org/abs/2307.11049gst)
  - Marcel Torne Villasevil, Max Balsells I Pamies, Zihan Wang, Samedh Desai, Tao Chen, Pulkit Agrawal, Abhishek Gupta
  - Key: human-in-the-loop feedback, bifurcating human feedback and policy learning
  - ExpEnv: Bandu, Block Stacking, Kitchen, and Pusher，Four rooms and Maze

- [MIMEx: Intrinsic Rewards from Masked Input Modeling](https://openreview.net/pdf?id=g1dMYenhe4)
  - Toru Lin, Allan Jabri
  - Key: pseudo-likelihood estimation with different mask distributions,
  - ExpEnv: PixMC-Sparse, DeepMind Control suite

- [Accelerating Exploration with Unlabeled Prior Data](https://openreview.net/pdf?id=Itorzn4Kwf)
  - Qiyang Li, Jason Zhang, Dibya Ghosh, Amy Zhang, Sergey Levine
  - Key: prior data without reward labels, learns a reward model from online experience, labels the unlabeled prior data with optimistic rewards
  - ExpEnv: AntMaze domain, Adroit hand manipulation domain, and a visual simulated robotic manipulation domain.

- [On the Convergence and Sample Complexity Analysis of Deep Q-Networks with ε-Greedy Exploration](https://openreview.net/pdf?id=HWGWeaN76q)
  - Shuai Zhang, Hongkang Li, Meng Wang, Miao Liu, Pin-Yu Chen, Songtao Lu, Sijia Liu, Keerthiram Murugesan, Subhajit Chaudhury
  - Key: ε-greedy exploration, convergence, sample complexity
  - ExpEnv: Numerical Experiments

- [Pitfall of Optimism: Distributional Reinforcement Learning by Randomizing Risk Criterion](https://openreview.net/pdf?id=v8u3EFAyW9)
  - Taehyun Cho, Seungyub Han, Heesoo Lee, Kyungjae Lee, Jungwoo Lee
  - Key: distributional reinforcement learning, randomizing risk criterion, optimistic exploration
  - ExpEnv: Atari 55 games.

- [CQM: Curriculum Reinforcement Learning with a Quantized World Model](https://openreview.net/pdf?id=tcotyjon2a)
  - Seungjae Lee, Daesol Cho, Jonghae Park, H. Jin Kim
  - Key: curriculum reinforcement learning, quantized world model, quantized world model
  - ExpEnv: PointNMaze

- [Safe Exploration in Reinforcement Learning: A Generalized Formulation and Algorithms](https://openreview.net/pdf?id=dQLsvKNwZC)
  - Akifumi Wachi, Wataru Hashimoto, Xun Shen, Kazumune Hashimoto
  - Key: safe exploration, generalized formulation, safe exploration algorithms, Meta-Algorithm for Safe Exploration
  - ExpEnv: grid-world and Safety Gym

- [Successor-Predecessor Intrinsic Exploration](https://openreview.net/pdf?id=ohKbQp0jIY)
  - Changmin Yu, Neil Burgess, Maneesh Sahani, Samuel J. Gershman
  - Key: retrospective structure of transition sequences, combining prospective and retrospective information
  - ExpEnv: grid worlds, MountainCar, Atari
  
- [Accelerating Reinforcement Learning with Value-Conditional State Entropy Exploration](https://arxiv.org/abs/2305.19476)
  - Dongyoung Kim, Jinwoo Shin, Pieter Abbeel, Younggyo Seo
  - Key: value-conditional state entropy exploration
  - ExpEnv: MiniGrid, DeepMind Control Suite, and Meta-World

- [ELDEN: Exploration via Local Dependencies](https://openreview.net/pdf?id=sL4pJBXkxu)
  - Zizhao Wang, Jiaheng Hu, Peter Stone, Roberto Martín-Martín
  - Key: local dependencies, exploration bonus, intrinsic motivation, encourages the discovery of new interactions between entities
  - ExpEnv: 2D grid worlds to 3D robotic tasks

</details>

### ICML 2023

<details open>
<summary>(Click to Collapse)</summary>

- [A Study of Global and Episodic Bonuses for Exploration in Contextual MDPs](https://openreview.net/pdf?id=1CqtvwHTKQ)
  - Mikael Henaff, Minqi Jiang, Roberta Raileanu
  - Key: global novelty bonuses, episodic novelty bonuses, shared structure
  - ExpEnv: Mini-Hack suite, Habitat and Montezuma’s Revenge

- [Curiosity in Hindsight: Intrinsic Exploration in Stochastic Environments](https://openreview.net/pdf?id=fIH2G4fnSy)
  - Daniel Jarrett, Corentin Tallec, Florent Altché, Thomas Mesnard, Rémi Munos, Michal Valko
  - Key: stochastic environments, disentangle “noise” from “novelty”, BYOL-Hindsight
  - ExpEnv: Pycolab Maze, Atari, Bank Heist

- [Representations and Exploration for Deep Reinforcement Learning using Singular Value Decomposition](https://openreview.net/pdf?id=p9wFuLpp0O)
  - Yash Chandak, Shantanu Thakoor, Zhaohan Daniel Guo, Yunhao Tang, Remi Munos, Will Dabney, Diana Borsa
  - Key: singular value decomposition, relative frequency of state visitations, scale this decomposition method to large-scale domains
  - ExpEnv: DMLab-30, DM-Hard-8

- [Reparameterized Policy Learning for Multimodal Trajectory Optimization](https://openreview.net/pdf?id=5Akrk9Ln6N)
   - Zhiao Huang, Litian Liang, Zhan Ling, Xuanlin Li, Chuang Gan, Hao Su
   - Key: multimodal policy parameterization, a generative model of optimal trajectories
   - ExpEnv: bandit, MetaWorld, 2D maze

- [Flipping Coins to Estimate Pseudocounts for Exploration in Reinforcement Learning ](https://openreview.net/pdf?id=4RvcXByvnR)
   - Sam Lobel, Akhil Bagaria, George Konidaris
   - Key: count-based exploration, veraging samples from the Rademacher distribution (or coin flips)
   - ExpEnv: Atari, D4RL, FETCH

- [Fast Rates for Maximum Entropy Exploration](https://openreview.net/pdf?id=wcUppxYfLH)
  - Daniil Tiapkin, Denis Belomestny, Daniele Calandriello, Éric Moulines, Rémi Munos, Alexey Naumov, Pierre Perrault, Yunhao Tang, Michal Valko, Pierre Ménard
  - Key: visitation entropy maximization, game-theoretic algorithm, trajectory entropy
  - ExpEnv: Double Chain MDP

- [Guiding Pretraining in Reinforcement Learning with Large Language Models](https://openreview.net/pdf?id=63704LH4v5)
  - Yuqing Du, OliviaWatkins, Zihan Wang, CÅLedric Colas, Trevor Darrell, Pieter Abbeel, Abhishek Gupta, Jacob Andreas
  - Key: uses background knowledge from text corpora to shape exploration, rewards an agent for achieving goals suggested by a language model prompted with a description of the agent’s current state.
  - ExpEnv: Crafter, Housekeep

- [Do Embodied Agents Dream of Pixelated Sheep?: Embodied Decision Making using Language Guided World Modelling](https://openreview.net/pdf?id=Rm5Qi57C5I)
  - Kolby Nottingham, Prithviraj Ammanabrolu, Alane Suhr, Yejin Choi, Hannaneh Hajishirzi, Sameer Singh, Roy Fox
  - Key: Abstract World Model (AWM) for planning and exploration, LLM-guided exploration, Dream phase and Wake phase, 
  - ExpEnv: Minecraft

- [Cell-Free Latent Go-Explore](https://openreview.net/pdf?id=4TtG42xJvC)
  - Quentin GallouÅLedec, Emmanuel DellandrÅLea
  - Key: Latent Go-Explore, a learned latent representation
  - ExpEnv: 2D maze, panda-gym, Atari

- [Go Beyond Imagination: Maximizing Episodic Reachability with World Models](https://openreview.net/pdf?id=JsAMuzA9o2)
  - Yao Fu, Run Peng, Honglak Lee
  - Key: an episodic intrinsic reward that is designed to maximize the stepwise reachability expansion
  - ExpEnv: Minigrid, DeepMind Control Suite

- [Efficient Online Reinforcement Learning with Offline Data](https://openreview.net/pdf?id=h11j9w1ucU)
  - Philip J. Ball, Laura Smith, Ilya Kostrikov, Sergey Levine
  - Key: Sample efficiency and exploration, simply apply existing off-policy methods to leverage offline data when learning online, key factors that most affect performance,  a set of recommendations
  - ExpEnv: D4RL AntMaze, Locomotion, Adroit

- [Anti-Exploration by Random Network Distillation](https://openreview.net/pdf?id=NRQ5lC8Dit)
  - Alexander Nikulin, Vladislav Kurenkov, Denis Tarasov, Sergey Kolesnikov
  - Key: an uncertainty estimator, anti-exploration bonus, Feature-wise Linear Modulation
  - ExpEnv: D4RL

- [The Impact of Exploration on Convergence and Performance of Multi-Agent Q-Learning Dynamics](https://openreview.net/pdf?id=agPrVQdnxT)
  - Aamal Hussain, Francesco Belardinelli, Dario Paccagnan
  - Key: How does exploration affect reinforcement learning dynamics in arbitrary games, even if convergence to an equilibrium cannot be guaranteed?
  - ExpEnv: Network Shapley Game, Network Chakraborty Game, Arbitrary Games

- [An Adaptive Entropy-Regularization Framework for Multi-Agent Reinforcement Learning](https://openreview.net/pdf?id=MP7HOGfLf3)
  - Woojun Kim, Youngchul Sung
  - Key: adaptive entropyregularization framework, proper level of exploration entropy, disentangled value function
  - ExpEnv: SMAC, multi-agent HalfCheetah

- [Lazy Agents: A New Perspective on Solving Sparse Reward Problem in Multi-agent Reinforcement Learning](https://openreview.net/pdf?id=DRu5BlRqrn)
  - Boyin Liu, Zhiqiang Pu, Yi Pan, Jianqiang Yi, Yanyan Liang, Du Zhang
  - Key: Lazy Agents Avoidance through Influencing External States, individual diligence intrinsic motivation (IDI) and collaborative diligence intrinsic motivation (CDI), external states transition model
  - ExpEnv: SMAC, Google Research Football

- [Automatic Intrinsic Reward Shaping for Exploration in Deep Reinforcement Learning](https://openreview.net/pdf?id=UyJJ1pnb0y)
  - Mingqi Yuan, Bo Li, Xin Jin, Wenjun Zeng
  - Key: selects shaping function from a predefined set, an intrinsic reward toolkit
  - ExpEnv: MiniGrid, Procgen, and DeepMind Control Suite

- [LESSON: Learning to Integrate Exploration Strategies for Reinforcement Learning via an Option Framework](https://openreview.net/pdf?id=vXcvrYJlVm)
  - Woojun Kim, Jeonghye Kim, Youngchul Sung
  - Key: option-critic model, adaptively select the most effective exploration strategy
  - ExpEnv: MiniGrid and Atari

</details>


### ICLR 2023

<details open>
<summary>(Click to Collapse)</summary>

- [Learnable Behavior Control: Breaking Atari Human World Records via Sample-Efficient Behavior Selection](https://openreview.net/pdf?id=FeWvD0L_a4) (Oral: 10, 8, 8)
  - Jiajun Fan, Yuzheng Zhuang, Yuecheng Liu, Jianye HAO, Bin Wang, Jiangcheng Zhu, Hao Wang, Shu-Tao Xia
  - Key: Learnable Behavioral Control, hybrid behavior mapping, a unified learnable process for behavior selection, bandit-based metacontrollers
  - ExpEnv: [Atari](https://github.com/openai/gym)
  
- [The Role of Coverage in Online Reinforcement Learning](https://openreview.net/pdf?id=LQIjzPdDt3q) (Oral: 8, 8, 5)
  - Tengyang Xie, Dylan J Foster, Yu Bai, Nan Jiang, Sham M. Kakade
  - Key: coverage conditions, data logging distribution, sample-efficient exploration, sequential extrapolation coefficient
  - ExpEnv: None

- [Near-optimal Policy Identification in Active Reinforcement Learning ](https://openreview.net/forum?id=3OR2tbtnYC-) (Oral: 8,8,8)
   - Xiang Li, Viraj Mehta, Johannes Kirschner, Ian Char, Willie Neiswanger, Jeff Schneider, Andreas Krause, Ilija Bogunovic
   - Key: kernelized least-squares value iteration, combines optimism with pessimism for active exploration
   - ExpEnv: Cartpole, Navigation, Tracking, Rotation, Branin-Hoo, Hartmann

- [Planning Goals for Exploration](https://openreview.net/pdf?id=6qeBuZSo7Pr) (Spotlight: 8, 8, 8, 8, 6)
  - Edward S. Hu, Richard Chang, Oleh Rybkin, Dinesh Jayaraman
  - Key: goal-conditioned, planning exploratory goals, world models, sampling-based planning algorithms
  - ExpEnv: Point Maze, Walker, Ant Maze, 3-Block Stacking

- [Pink Noise Is All You Need: Colored Noise Exploration in Deep Reinforcement Learning](https://openreview.net/pdf?id=hQ9V5QN27eS) (Spotlight: 8, 8, 8)
  - Onno Eberhard, Jakob Hollenstein, Cristina Pinneri, Georg Martius
  - Key: continuous action spaces, temporally correlated noise, colored noise
  - ExpEnv: [DeepMind Control Suite](https://github.com/deepmind/dm_control), [Atari](https://github.com/openai/gym), Adroit hand suite

- [Learning About Progress From Experts](https://openreview.net/pdf?id=sKc6fgce1zs) (Spotlight: 8, 8, 6)
  - Jake Bruce, Ankit Anand, Bogdan Mazoure, Rob Fergus
  - Key: the use of expert demonstrations, long-horizon tasks, learn a monotonically increasing function that summarizes progress.
  - ExpEnv: [NetHack](https://github.com/NetHack/NetHack)

- [DEP-RL: Embodied Exploration for Reinforcement Learning in Overactuated and Musculoskeletal Systems](https://openreview.net/pdf?id=C-xa_D3oTj6) (Spotlight: 10, 8, 8, 8)
  - Pierre Schumacher, Daniel Haeufle, Dieter Büchler, Syn Schmitt, Georg Martius
  - Key: large overactuated action spaces, differential extrinsic plasticity, state-space covering exploration.
  - ExpEnv: musculoskeletal systems: torquearm, arm26, humanreacher, ostrich-foraging, ostrich-run, human-run, human-hop

- [Does Zero-Shot Reinforcement Learning Exist?](https://openreview.net/pdf?id=MYEap_OcQI) (Spotlight: 10, 8, 8,3)
  - Ahmed Touati, Jérémy Rapin, Yann Ollivier
  - Key: zero-shot RL agent, disentangle universal representation learning from exploration, SFs with Laplacian eigenfunctions.
  - ExpEnv: Unsupervised RL and ExORL benchmarks

- [Human-level Atari 200x faster](https://openreview.net/pdf?id=JtC6yOHRoJJ) (Poster: 8, 8, 3)
  - Steven Kapturowski, Víctor Campos, Ray Jiang, Nemanja Rakicevic, Hado van Hasselt, Charles Blundell, Adria Puigdomenech Badia
  - Key: 200-fold reduction of experience, a more robust and efficient agent
  - ExpEnv: Atari 57

- [Learning Achievement Structure for Structured Exploration in Domains with Sparse Reward](https://openreview.net/pdf?id=NDWl9qcUpvy) (Poster: 8, 8, 5, 5)
  - Zihan Zhou, Animesh Garg
  - Key: achievement-based environments, recovered dependency graph
  - ExpEnv: Crafter, TreeMaze

- [Safe Exploration Incurs Nearly No Additional Sample Complexity for Reward-Free RL](https://openreview.net/pdf?id=wNUgn1n6esQ) (Poster: 8, 8, 6, 6)
  - Ruiquan Huang, Jing Yang, Yingbin Liang
  - Key: reward-free reinforcement learning, reduce the uncertainty in the estimated model with minimum
  number of trajectories.
  - ExpEnv: tabular MDPs, Low-rank MDP

- [Latent State Marginalization as a Low-cost Approach to Improving Exploration](https://openreview.net/pdf?id=b0UksKFcTOL) (Poster: 6, 6, 6)
  - Dinghuai Zhang, Aaron Courville, Yoshua Bengio, Qinqing Zheng, Amy Zhang, Ricky T. Q. Chen
  - Key: adoption of latent variable policies within the MaxEnt framework, low-cost marginalization of the latent state
  - ExpEnv: [DeepMind Control Suite](https://github.com/deepmind/dm_control)

- [Revisiting Curiosity for Exploration in Procedurally Generated Environments](https://openreview.net/pdf?id=j3GK3_xZydY) (Poster: 8, 8, 5, 3, 3)
  - Kaixin Wang, Kuangqi Zhou, Bingyi Kang, Jiashi Feng, Shuicheng YAN
  - Key: lifelong intrinsic rewards and episodic intrinsic rewards，the performance of all lifelong-episodic combinations
  - ExpEnv: [MiniGrid](https://github.com/Farama-Foundation/Minigrid)

- [MoDem: Accelerating Visual Model-Based Reinforcement Learning with Demonstrations](https://openreview.net/pdf?id=JdTnc9gjVfJ) (Poster: 8, 6, 6, 6)
  - Nicklas Hansen, Yixin Lin, Hao Su, Xiaolong Wang, Vikash Kumar, Aravind Rajeswaran
  - Key: Key ingredients for leveraging demonstrations in model learning
  - ExpEnv: Adroit, Meta-World, [DeepMind Control Suite](https://github.com/deepmind/dm_control)

- [Simplifying Model-based RL: Learning Representations, Latent-space Models, and Policies with One Objective](https://openreview.net/pdf?id=MQcmfgRxf7a) (Poster: 8, 6, 6, 6, 6)
  - Raj Ghugare, Homanga Bharadhwaj, Benjamin Eysenbach, Sergey Levine, Russ Salakhutdinov
  - Key: alignment between these auxiliary objectives and the RL objective,  a lower bound on expected returns
  - ExpEnv: model-based benchmark

- [EUCLID: Towards Efficient Unsupervised Reinforcement Learning with Multi-choice Dynamics Model](https://openreview.net/pdf?id=9-tjK93-rP) (Poster:  6, 6, 6, 6)
  - Yifu Yuan, Jianye HAO, Fei Ni, Yao Mu, YAN ZHENG, Yujing Hu, Jinyi Liu, Yingfeng Chen, Changjie Fan
  - Key: transition dynamics modeling, multi-choice dynamics model, sampling efficiency
  - ExpEnv: URLB

- [Guarded Policy Optimization with Imperfect Online Demonstrations](https://openreview.net/pdf?id=O5rKg7IRQIO) (Oral: 8, 8, 6, 5)
  - Zhenghai Xue, Zhenghao Peng, Quanyi Li, Zhihan Liu, Bolei Zhou
  - Key: teacher-student shared control, safety guarantee and exploration guidance, trajectory-based value estimation
  - ExpEnv: MetaDrive

</details>

### NeurIPS 2022

<details open>
<summary>(Click to Collapse)</summary>

- [Redeeming Intrinsic Rewards via Constrained Optimization](https://williamd4112.github.io/pubs/neurips22_eipo.pdf) (Poster: 8, 7, 7)
  - Eric Chen, Zhang-Wei Hong, Joni Pajarinen, Pulkit Agrawal
  - Key:  automatically tunes the importance of the intrinsic reward, principled constrained policy optimization procedure
  - ExpEnv: Atari

- [You Only Live Once: Single-Life Reinforcement Learning via Learned Reward Shaping](https://openreview.net/pdf?id=303XqIQ5c_d) (Poster: 6, 6, 5, 5)
  - Annie S. Chen, Archit Sharma, Sergey Levine, Chelsea Finn
  - Key: single-life reinforcement learning, Q-weighted adversarial learning (QWALE), distribution matching strategy
  - ExpEnv: Tabletop-Organization, Pointmass, modified HalfCheetah, modified Franka-Kitchen

- [Curious Exploration via Structured World Models Yields Zero-Shot Object Manipulation](https://openreview.net/pdf?id=NnuYZ1el24C) (Poster: 8, 7, 6)
  - Cansu Sancaktar, Sebastian Blaes, Georg Martius
  - Key: self-reinforcing cycle between good models and good exploration, zero-shot generalization to downstream tasks via model-based planning
  - ExpEnv: Playground, Fetch Pick & Place Construction

- [Model-based Lifelong Reinforcement Learning with Bayesian Exploration](https://openreview.net/pdf?id=6I3zJn9Slsb) (Poster: 7, 6, 6)
  - Haotian Fu, Shangqun Yu, Michael Littman, George Konidaris
  - Key: hierarchical Bayesian posterior
  - ExpEnv:  HiP-MDP versions of Mujoco, Meta-world
  
- [On the Statistical Efficiency of Reward-Free Exploration in Non-Linear RL](https://openreview.net/pdf?id=65eqtvEShR8) (Poster: 7, 6, 5, 5)
  - Jinglin Chen, Aditya Modi, Akshay Krishnamurthy, Nan Jiang, Alekh Agarwal
  - Key: sample-efficient reward-free exploration, explorability or reachability assumptions
  - ExpEnv: None

- [DOPE: Doubly Optimistic and Pessimistic Exploration for Safe Reinforcement Learning](https://openreview.net/forum?id=U4BUMoVTrB2) (Poster: 8, 7, 4)
  - Archana Bura, Aria Hasanzadezonuzy, Dileep Kalathil, Srinivas Shakkottai, Jean-Francois Chamberland
  - Key: model-based safe RL, finite-horizon Constrained Markov Decision Process, reward bonus for exploration (optimism) with a conservative constraint (pessimism)
  - ExpEnv: Factored CMDP environment

- [Bayesian Optimistic Optimization: Optimistic Exploration for Model-based Reinforcement Learning](https://openreview.net/pdf?id=GdHVClGh9N)
  - Chenyang Wu, Tianci Li, Zongzhang Zhang, Yang Yu
  - Key: Optimism in the face of uncertainty (OFU), Bayesian optimistic optimization
  - ExpEnv:  RiverSwim, Chain, Random MDPs.

- [Active Exploration for Inverse Reinforcement Learning](https://openreview.net/forum?id=TPOJzwv2pc) (Poster: 7, 7, 7, 7)
  - David Lindner, Andreas Krause, Giorgia Ramponi 
  - Key: actively explores an unknown environment and expert policy,  does not require a generative model of the environment
  - ExpEnv: Four Paths, Random MDPs, Double Chain, Chain, Gridworld

- [Exploration-Guided Reward Shaping for Reinforcement Learning under Sparse Rewards](https://openreview.net/pdf?id=W7HvKO1erY) (Poster: 6, 6, 4)
  - Rati Devidze, Parameswaran Kamalaruban, Adish Singla
  - Key: reward shaping, intrinsic reward function, exploration-based bonuses.
  - ExpEnv: Chain, Room, Linek

- [Monte Carlo Augmented Actor-Critic for Sparse Reward Deep Reinforcement Learning from Suboptimal Demonstrations](https://openreview.net/pdf?id=FLzTj4ia8BN) (Poster: 6, 6, 5, 5)
  - Albert Wilcox, Ashwin Balakrishna, Jules Dedieu, Wyame Benslimane, Daniel S. Brown, Ken Goldberg
  - Key: parameter free, the maximum of the standard TD target and a Monte Carlo estimate of the reward-to-go.
  - ExpEnv: Pointmass Navigation, Block Extraction, Sequential Pushing, Door Opening, Block Lifting
  
- [Incentivizing Combinatorial Bandit Exploration](https://openreview.net/pdf?id=ITXgYOFi8b) (Poster: 7, 6, 5, 3)
  - Xinyan Hu, Dung Daniel Ngo, Aleksandrs Slivkins, and Zhiwei Steven Wu
  - Key: incentivized exploration, large,structured action sets and highly correlated beliefs, combinatorial semi-bandits.
  - ExpEnv: None
  
</details>

### ICML 2022

<details open>
<summary>(Click to Collapse)</summary>


- [From Dirichlet to Rubin: Optimistic Exploration in RL without Bonuses](https://arxiv.org/pdf/2205.07704) (Oral)
  - Daniil Tiapkin, Denis Belomestny, Eric Moulines, Alexey Naumov, Sergey Samsonov, Yunhao Tang, Michal Valko, Pierre Menard
  - Key: Bayes-UCBVI, regret bound, quantile of a Q-value function posterior, anticoncentration inequality for a Dirichlet weighted sum
  - ExpEnv: simple tabular grid-world env, [Atari](https://github.com/openai/gym)

- [The Importance of Non-Markovianity in Maximum State Entropy Exploration](https://arxiv.org/pdf/2202.03060) (Oral)
  - Mirco Mutti, Riccardo De Santi, Marcello Restelli
  - Key: maximum state entropy exploration, non-Markovianity, finite-sample regime
  - ExpEnv: 3State, River Swim

- [Phasic Self-Imitative Reduction for Sparse-Reward Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2206.12030) (Spotlight) 
  - Yunfei Li, Tian Gao, Jiaqi Yang, Huazhe Xu, Yi Wu
  - Key:  sparse-reward goal-conditioned, RL/SL phasic, task reduction
  - ExpEnv: Sawyer Push, [Ant Maze](https://github.com/deepmind/dm_control), Stacking

- [Thompson Sampling for (Combinatorial) Pure Exploration](https://arxiv.org/abs/2206.09150) (Spotlight)
  - Siwei Wang, Jun Zhu
  - Key: combinatorial pure exploration, Thompson Sampling, lower complexity
  - ExpEnv: combinatorial [multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit)

- [Near-Optimal Algorithms for Autonomous Exploration and Multi-Goal Stochastic Shortest Path](https://arxiv.org/pdf/2205.10729.pdf) (Spotlight)
  - Haoyuan Cai, Tengyu Ma, Simon Du
  - Key: incremental autonomous exploration, stronger sample complexity bounds, multi-goal stochastic shortest path
  - ExpEnv: hard MDP

- [Safe Exploration for Efficient Policy Evaluation and Comparison](https://arxiv.org/pdf/2202.13234.pdf) (Spotlight)
  - Runzhe Wan, Branislav Kveton, Rui Song
  - Key:  efficient and safe data collection for bandit policy evaluation.
  - ExpEnv: [multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit), contextual multi-armed bandit, linear bandits
  
</details>

### ICLR 2022

<details open>
<summary>(Click to Collapse)</summary>

- [The Information Geometry of Unsupervised Reinforcement Learning](https://openreview.net/pdf?id=3wU2UX0voE) (Oral: 8, 8, 8)
   - Benjamin Eysenbach, Ruslan Salakhutdinov, Sergey Levine
   - Key: unsupervised skill discovery, mutual information objective, adversarially-chosen reward functions
   - ExpEnv: None
   
- [When should agents explore?](https://arxiv.org/abs/2108.11811) (Spotlight: 8, 8, 6, 6)
  - Miruna Pislar, David Szepesvari, Georg Ostrovski, Diana Borsa, Tom Schaul
  - Key: mode-switching, non-monolithic exploration, intra-episodic exploration
  - ExpEnv: [Atari](https://github.com/openai/gym)

- [Learning more skills through optimistic exploration](https://openreview.net/pdf?id=cU8rknuhxcDJ) (Spotlight: 8, 8, 8, 6)
  - DJ Strouse, Kate Baumli, David Warde-Farley, Vlad Mnih, Steven Hansen
  - Key: discriminator disagreement intrinsic reward, information gain auxiliary objective
  - ExpEnv: tabular grid world, [Atari](https://github.com/openai/gym)

- [Learning Long-Term Reward Redistribution via Randomized Return Decomposition](https://arxiv.org/abs/2111.13485) (Spotlight: 8, 8, 8, 5)
  - Zhizhou Ren, Ruihan Guo, Yuan Zhou, Jian Peng
  - Key: sparse and delayed rewards, randomized return decomposition
  - ExpEnv: [MuJoCo](https://github.com/openai/mujoco-py)

- [Reinforcement Learning with Sparse Rewards using Guidance from Offline Demonstration](https://openreview.net/pdf?id=YJ1WzgMVsMt) (Spotlight: 8, 8, 8, 6, 6)
  - Desik Rengarajan, Gargi Vaidya, Akshay Sarvesh, Dileep Kalathil, Srinivas Shakkottai
  - Key: learning online with guidance offline
  - ExpEnv: [MuJoCo](https://github.com/openai/mujoco-py), [TurtleBot](https://www.turtlebot.com/) (Waypoint tracking, Obstacle avoidance)

- [Generative Planning for Temporally Coordinated Exploration in Reinforcement Learning](https://openreview.net/pdf?id=YZHES8wIdE) (Spotlight: 8, 8, 8, 6)
  - Haichao Zhang, Wei Xu, Haonan Yu
  - Key: generative planning method, temporally coordinated exploration, crude initial plan
  - ExpEnv: [classic continuous control env](https://github.com/openai/gym), [CARLA](https://github.com/carla-simulator/carla)

- [Learning Altruistic Behaviours in Reinforcement Learning without External Rewards](https://arxiv.org/abs/2107.09598) (Spotlight: 8, 8, 6, 6)
  - Tim Franzmeyer, Mateusz Malinowski, João F. Henriques
  - Key: altruistic behaviour, task-agnostic
  - ExpEnv: grid world env, [foraging](https://github.com/semitable/lb-foraging), [multi-agent tag](https://github.com/Farama-Foundation/PettingZoo/tree/master/pettingzoo/mpe/simple_tag)

- [Anti-Concentrated Confidence Bonuses for Scalable Exploration](https://arxiv.org/abs/2110.11202) (Poster: 8, 6, 5)
  - Jordan T. Ash, Cyril Zhang, Surbhi Goel, Akshay Krishnamurthy, Sham Kakade
  - Key: anti-concentrated confidence bounds, elliptical bonus
  - ExpEnv: [multi-armed bandit](https://en.wikipedia.org/wiki/Multi-armed_bandit), [Atari](https://github.com/openai/gym)

- [Lipschitz-constrained Unsupervised Skill Discovery](https://arxiv.org/abs/2202.00914) (Poster: 8, 6, 6, 6)
  - Seohong Park, Jongwook Choi, Jaekyeom Kim, Honglak Lee, Gunhee Kim
  - Key: unsupervised skill discovery, Lipschitz-constrained
  - ExpEnv: [MuJoCo](https://github.com/openai/mujoco-py)
  
- [LIGS: Learnable Intrinsic-Reward Generation Selection for Multi-Agent Learning](https://arxiv.org/pdf/2112.02618.pdf) (Poster: 8, 6, 5, 5)
  - David Henry Mguni, Taher Jafferjee, Jianhong Wang, Nicolas Perez-Nieves, Oliver Slumbers, Feifei Tong, Yang Li, Jiangcheng Zhu, Yaodong Yang, Jun Wang
  - Key: multi-agent, coordinated exploration and behaviour, learnable intrinsic-reward generation selection, switching controls
  - ExpEnv: [foraging](https://github.com/semitable/lb-foraging), [StarCraft II](https://github.com/oxwhirl/smac)

- [Multi-Stage Episodic Control for Strategic Exploration in Text Games](https://openreview.net/forum?id=Ek7PSN7Y77z) (Spotlight: 8, 8, 6, 6)
  - Jens Tuyls, Shunyu Yao, Sham M. Kakade, Karthik R Narasimhan
  - Key: multi-stage approach, policy decomposition
  - ExpEnv: [Jericho](https://github.com/microsoft/jericho)

- [On the Convergence of the Monte Carlo Exploring Starts Algorithm for Reinforcement Learning](https://openreview.net/forum?id=JzNB0eA2-M4) (Poster: 8, 8, 5, 5)
  - Che Wang, Shuhan Yuan, Kai Shao, Keith Ross
  - Key: Monte Carlo exploring starts, optimal policy feed-forward MDPs
  - ExpEnv: [blackjack](https://github.com/topics/blackjack-game), cliff Walking
  
</details>

### NeurIPS 2021

<details open>
<summary>(Click to Collapse)</summary>

- [Interesting Object, Curious Agent: Learning Task-Agnostic Exploration](https://arxiv.org/abs/2111.13119) (Oral: 9, 8, 8, 8)
  - Simone Parisi, Victoria Dean,Deepak Pathak, Abhinav Gupta
  - Key: task-agnostic exploration, agent-centric component, environment-centric component
  - ExpEnv: [MiniGrid](https://github.com/Farama-Foundation/Minigrid), [Habitat](https://github.com/facebookresearch/habitat-sim)

- [Tactical Optimism and Pessimism for Deep Reinforcement Learning](https://arxiv.org/pdf/2102.03765.pdf) (Poster: 9, 7, 6, 6) 
  - Ted Moskovitz, Jack Parker-Holder, Aldo Pacchiano, Michael Arbel, Michael Jordan
  - Key: Tactical Optimistic and Pessimistic estimation, multi-arm bandit problem
  - ExpEnv: [MuJoCo](https://github.com/openai/mujoco-py)

- [Which Mutual-Information Representation Learning Objectives are Sufficient for Control?](https://arxiv.org/pdf/2106.07278.pdf) (Poster: 7, 6, 6, 5) 
  - Kate Rakelly, Abhishek Gupta,Carlos Florensa, Sergey Levine
  - Key: mutual information objectives, sufficiency of a state representation
  - ExpEnv: catcher, catcher-grip

- [On the Theory of Reinforcement Learning with Once-per-Episode Feedback](https://openreview.net/pdf?id=-uFBxNwRHa2) (Poster: 6, 5, 5, 4) 
  - Niladri S. Chatterji, Aldo Pacchiano, Peter L. Bartlett, Michael I. Jordan
  - Key: binary feedback, sublinear regret
  - ExpEnv: None

- [MADE: Exploration via Maximizing Deviation from Explored Regions](https://openreview.net/pdf?id=DTVfEJIL3DB) (Poster: 7, 7, 6, 5)
  - Tianjun Zhang, Paria Rashidinejad, Jiantao Jiao, Yuandong Tian, Joseph Gonzalez, Stuart Russell
  - Key: maximizing deviation from the explored regions, intrinsic reward
  - ExpEnv: [MiniGrid](https://github.com/Farama-Foundation/Minigrid), [DeepMind Control Suite](https://github.com/deepmind/dm_control)

- [Adversarial Intrinsic Motivation for Reinforcement Learning](https://arxiv.org/pdf/2105.13345.pdf) (Poster: 7, 7, 6) 
  - Ishan Durugkar, Mauricio Tec, Scott Niekum, Peter Stone
  - Key: the Wasserstein-1 distance, goal-conditioned, quasimetric, adversarial intrinsic motivation
  - ExpEnv: Grid World, Fetch Robot (based on [MuJoCo](https://github.com/openai/mujoco-py))

- [Information Directed Reward Learning for Reinforcement Learning](https://arxiv.org/pdf/2102.12466.pdf) (Poster: 9, 8, 7, 6) 
  - David Lindner, Matteo Turchetta, Sebastian Tschiatschek, Kamil Ciosek, Andreas Krause
  - Key: expert queries, Bayesian model of the reward, maximize the information gain
  - ExpEnv: [MuJoCo](https://github.com/openai/mujoco-py)

- [Dynamic Bottleneck for Robust Self-Supervised Exploration](https://openreview.net/pdf?id=-t6TeG3A6Do) (Poster: 8, 6, 6, 6)
  - Chenjia Bai, Lingxiao Wang, Lei Han, Animesh Garg, Jianye Hao, Peng Liu, Zhaoran Wang
  - Key: Dynamic Bottleneck, information gain
  - ExpEnv: [Atari](https://github.com/openai/gym)

- [Hierarchical Skills for Efficient Exploration](https://arxiv.org/abs/2110.10809) (Poster: 7, 6, 6, 6)
  - Jonas Gehring, Gabriel Synnaeve, Andreas Krause, Nicolas Usunier
  - Key: hierarchical skill learning, balance between generality and specificity, skills of varying complexity
  - ExpEnv: Hurdles, Limbo, Stairs, GoalWall PoleBalance (based on [MuJoCo](https://github.com/openai/mujoco-py))

- [Exploration-Exploitation in Multi-Agent Competition: Convergence with Bounded Rationality](https://openreview.net/pdf?id=OSLVL-tIBei) (spotlight: 8, 6, 6)
  - Stefanos Leonardos, Georgios Piliouras, Kelly Spendlove
  - Key: competitive multi-agent, balance between game rewards and exploration costs, unique quantal-response equilibrium
  - ExpEnv: Two-Agent Weighted Zero-Sum Games

- [NovelD: A Simple yet Effective Exploration Criterion](https://proceedings.neurips.cc/paper/2021/file/d428d070622e0f4363fceae11f4a3576-Paper.pdf) (Poster: 7, 6, 6, 6)
  - Tianjun Zhang, Huazhe Xu, Xiaolong Wang, Yi Wu, Kurt Keutzer, Joseph E. Gonzalez, Yuandong Tian
  - Key: weighting every novel area approximately equally
  - ExpEnv: [MiniGrid](https://github.com/Farama-Foundation/Minigrid), [NetHack](https://github.com/NetHack/NetHack), [Atari](https://github.com/openai/gym)

- [Episodic Multi-agent Reinforcement Learning with Curiosity-driven Exploration](https://arxiv.org/pdf/2111.11032.pdf) (Poster: 7, 6, 6, 5)
  - Lulu Zheng, Jiarui Chen, Jianhao Wang, Jiamin He, Yujing Hu, Yingfeng Chen, Changjie Fan, Yang Gao, Chongjie Zhang
  - Key: episodic Multi-agent, curiosity-driven exploration, prediction errors, episodic memory
  - ExpEnv: [Predator-Prey](https://github.com/Farama-Foundation/PettingZoo), [StarCraft II](https://github.com/oxwhirl/smac)

- [Learning Diverse Policies in MOBA Games via Macro-Goals](https://proceedings.neurips.cc/paper/2021/file/86dba86754c0ad93997a11fa947d97b2-Paper.pdf) (Poster: 7, 6, 5, 5)
  - Yiming Gao, Bei Shi, Xueying Du, Liang Wang, Guangwei Chen, Zhenjie Lian, Fuhao Qiu, Guonan Han, Weixuan Wang, Deheng Ye, Qiang Fu, Wei Yang, Lanxiao Huang
  - Key: MOBA-game, policy diversity, Macro-Goals Guided framework, Meta-Controller, human demonstrations
  - ExpEnv: [honor of kings](https://www.honorofkings.com/)

- [CIC: Contrastive Intrinsic Control for Unsupervised Skill Discovery](https://openreview.net/pdf/f6d399de0d94e1c67c8b556e4ab6c0ee5b77a10f.pdf) (not accepted now: 8, 8, 6, 3)
    - Michael Laskin, Hao Liu, Xue Bin Peng, Denis Yarats, Aravind Rajeswaran, Pieter Abbeel
    - Key: decomposition of the mutual information, particle estimator, contrastive learning
    - ExpEnv: [URLB](https://openreview.net/pdf?id=lwrPkQP_is)
    
</details>

### Classic Exploration RL Papers

<details open>
<summary>(Click to Collapse)</summary>

- [Using Confidence Bounds for Exploitation-Exploration Trade-offs](https://www.jmlr.org/papers/volume3/auer02a/auer02a.pdf) *Journal of Machine Learning Research, 2002*
  - Peter Auer
  - Key: linear contextual bandits
  - ExpEnv: None

<!-- 
- [How can we define intrinsic motivation?](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.567.6524&rep=rep1&type=pdf) *Conf. on Epigenetic Robotics, 2008*
  - Pierre-Yves Oudeyer, Frederic Kaplan. 
  - Key: intrinsic motivation
  - ExpEnv: None
-->

- [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146) *WWW 2010*
  - Lihong Li, Wei Chu, John Langford, Robert E. Schapire
  - Key: LinUCB
  - ExpEnv: Yahoo! Front Page Today Module dataset

- [(More) Efficient Reinforcement Learning via Posterior Sampling](https://arxiv.org/pdf/1306.0940.pdf) *NeurIPS 2013*
  - Ian Osband, Benjamin Van Roy, Daniel Russo
  - Key:  prior distribution, posterior sampling
  - ExpEnv: RiverSwim

- [An empirical evaluation of thompson sampling](http://papers.nips.cc/paper/4321-an-empirical-evaluation-of-thompson-sampling.pdf) *NeurIPS 2011*
  - Olivier Chapelle, Lihong Li
  - Key: Thompson sampling, empirical results
  - ExpEnv: None

- [A Tutorial on Thompson Sampling](https://arxiv.org/pdf/1707.02038.pdf) *arxiv 2017*
  - Daniel J. Russo, Benjamin Van Roy, Abbas Kazerouni, Ian Osband, Zheng Wen
  - Key: Thompson sampling
  - ExpEnv: None

- [Unifying Count-Based Exploration and Intrinsic Motivation](https://arxiv.org/abs/1606.01868) *NeurIPS 2016*
  - Marc G. Bellemare, Sriram Srinivasan, Georg Ostrovski, Tom Schaul, David Saxton, Remi Munos
  - Key: intrinsic motivation, density models, pseudo-count
  - ExpEnv: [Atari](https://github.com/openai/gym)

- [Deep Exploration via Bootstrapped DQN](https://arxiv.org/abs/1602.04621) *NeurIPS 2016*
  - Ian Osband, Charles Blundell, Alexander Pritzel, Benjamin Van Roy
  - Key: temporally-extended (or deep) exploration, randomized value functions, bootstrapped DQN
  - ExpEnv: [Atari](https://github.com/openai/gym)

- [VIME: Variational information maximizing exploration](https://arxiv.org/abs/1605.09674) *NeurIPS 2016*
  - Rein Houthooft, Xi Chen, Yan Duan, John Schulman, Filip De Turck, Pieter Abbeel
  - Key: maximization of information gain, belief of environment dynamics, variational inference in Bayesian neural networks
  - ExpEnv: [rllab](https://github.com/rll/rllab)

- [\#Exploration: A Study of Count-Based Exploration for Deep Reinforcement Learning](http://papers.neurips.cc/paper/6868-exploration-a-study-of-count-based-exploration-for-deep-reinforcement-learning.pdf) *NeurIPS 2017*
  - Haoran Tang, Rein Houthooft, Davis Foote, Adam Stooke, Xi Chen, Yan Duan, John Schulman, Filip De Turck, Pieter Abbeel
  - Key: hash cont, intrinsic motivation
  - ExpEnv: [rllab](https://github.com/rll/rllab), [Atari](https://github.com/openai/gym)

- [EX2: Exploration with Exemplar Models for Deep Reinforcement Learning](https://papers.nips.cc/paper/2017/file/1baff70e2669e8376347efd3a874a341-Paper.pdf) *NeurIPS 2017*
   - Justin Fu, John D. Co-Reyes, Sergey Levine
   - Key: novelty detection, discriminatively trained exemplar models, implicit density estimation
   - ExpEnv: [VizDoom](https://github.com/mwydmuch/ViZDoom), [Atari](https://github.com/openai/gym)

- [Hindsight Experience Replay](https://arxiv.org/pdf/1707.01495.pdf) *NeurIPS 2017*
  - Marcin Andrychowicz, Filip Wolski, Alex Ray, Jonas Schneider, Rachel Fong, Peter Welinder, Bob McGrew, Josh Tobin, Pieter Abbeel, Wojciech Zaremba
  - Key: hindsight experience replay, implicit curriculum
  - ExpEnv: pushing, sliding, pick-and-place, physical robot

- [Curiosity-driven exploration by self-supervised prediction](https://arxiv.org/abs/1705.05363) *ICML 2017*
  - Deepak Pathak, Pulkit Agrawal, Alexei A. Efros, Trevor Darrell
  - Key: curiosity, self-supervised inverse dynamics model
  - ExpEnv: [VizDoom](https://github.com/mwydmuch/ViZDoom), [Super Mario Bros](https://supermario-game.com/)

- [Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732) *AAAI 2018*
  - Todd Hester, Matej Vecerik, Olivier Pietquin, Marc Lanctot, Tom Schaul, Bilal Piot, Dan Horgan, John Quan, Andrew Sendonaris, Gabriel Dulac-Arnold, Ian Osband, John Agapiou, Joel Z. Leibo, Audrunas Gruslys
  - Key: combining temporal difference updates with supervised classification of the demonstrator’s actions
  - ExpEnv: [Atari](https://github.com/openai/gym)

- [Noisy Networks For Exploration](https://openreview.net/pdf?id=rywHCPkAW) *ICLR 2018*
    - Meire Fortunato, Mohammad Gheshlaghi Azar, Bilal Piot, Jacob Menick, Matteo Hessel, Ian Osband, Alex Graves, Volodymyr Mnih, Remi Munos, Demis Hassabis, Olivier Pietquin, Charles Blundell, Shane Legg
    - Key: learned parametric noise
    - ExpEnv: [Atari](https://github.com/openai/gym)

- [Exploration by random network distillation](https://arxiv.org/abs/1810.12894) *ICLR 2018*
  - Yuri Burda, Harrison Edwards, Amos Storkey, Oleg Klimov
  - Key: random network distillation
  - ExpEnv: [Atari](https://github.com/openai/gym)

- [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor](https://arxiv.org/abs/1801.01290)  *ICML 2018*
  - Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, Sergey Levine
  - Key: soft actor critic, maximum entropy, policy iteration
  - ExpEnv: [MuJoCo](https://github.com/openai/mujoco-py)
  
- [Large-Scale Study of Curiosity-Driven Learning](https://arxiv.org/abs/1808.04355)  *ICLR 2019*
  - Yuri Burda, Harri Edwards & Deepak Pathak, Amos Storkey, Trevor Darrell, Alexei A. Efros
  - Key: curiosity, prediction error, purely curiosity-driven learning, feature spaces
  - ExpEnv: [Atari](https://github.com/openai/gym), [Super Mario Bros](https://supermario-game.com/)

- [Diversity is all you need: Learning skills without a reward function](https://arxiv.org/abs/1802.06070) *ICLR 2019*
  - Benjamin Eysenbach, Abhishek Gupta, Julian Ibarz, Sergey Levine
  - Key: maximizing an information theoretic objective, unsupervised emergence of diverse skills
  - ExpEnv: [MuJoCo](https://github.com/openai/mujoco-py)
  
- [Episodic Curiosity through Reachability](https://arxiv.org/abs/1810.02274) *ICLR 2019*
  - Nikolay Savinov, Anton Raichuk, Rapha¨el Marinier, Damien Vincent, Marc Pollefeys, Timothy Lillicrap, Sylvain Gelly
  - Key: curiosity, episodic memory, how many environment steps it takes to reach the current observation
  - ExpEnv: [VizDoom](https://github.com/mwydmuch/ViZDoom), [DMLab](https://github.com/deepmind/lab), [MuJoCo](https://github.com/openai/mujoco-py)

- [Self-Supervised Exploration via Disagreement](https://arxiv.org/abs/1906.04161) *ICML 2019*
  - Deepak Pathak, Dhiraj Gandhi, Abhinav Gupta
  - Key:  ensemble of dynamics models, maximize the disagreement of those ensembles, differentiable manner
  - ExpEnv: Noisy MNIST, [Atari](https://github.com/openai/gym), [MuJoCo](https://github.com/openai/mujoco-py), [Unity](https://unity.com/products/machine-learning-agents), real robot

- [EMI: Exploration with Mutual Information](https://arxiv.org/abs/1810.01176) *ICML 2019*
  - Hyoungseok Kim, Jaekyeom Kim, Yeonwoo Jeong, Sergey Levine, Hyun Oh Song
  - Key: embedding representation of states and actions, forward prediction, mutual information
  - ExpEnv: [Atari](https://github.com/openai/gym), [MuJoCo](https://github.com/openai/mujoco-py)

- [Making Efficient Use of Demonstrations to Solve Hard Exploration Problems](https://arxiv.org/abs/1909.01387) *arxiv 2019*
    - Caglar Gulcehre, Tom Le Paine, Bobak Shahriari, Misha Denil, Matt Hoffman, Hubert Soyer, Richard Tanburn, Steven Kapturowski, Neil Rabinowitz, Duncan Williams, Gabriel Barth-Maron, Ziyu Wang, Nando de Freitas
    - Key: R2D2, makes efficient use of demonstrations, hard exploration problems
    - ExpEnv: [Atari](https://github.com/openai/gym)

- [Optimistic Exploration even with a Pessimistic Initialisation](http://www.cs.ox.ac.uk/people/shimon.whiteson/pubs/rashidiclr20.pdf) *ICLR 2020*
    - Tabish Rashid, Bei Peng, Wendelin Böhmer, Shimon Whiteson
    - Key: pessimistically initialised Q-values, count-derived bonuses, optimism during both action selection and bootstrapping
    - ExpEnv: randomised chain, Maze, [Montezuma’s Revenge](https://github.com/openai/gym)

- [RIDE: Rewarding Impact-Driven Exploration for Procedurally-Generated Environments](https://openreview.net/pdf?id=rkg-TJBFPB) *ICLR 2020*
    - Roberta Raileanu, Tim Rocktäschel
    - Key: lead to significant changes in its learned state representation
    - ExpEnv: [MiniGrid](https://github.com/Farama-Foundation/Minigrid)

- [Never give up: Learning directed exploration strategies](https://arxiv.org/abs/2002.06038) *ICLR 2020*
  - Adrià Puigdomènech Badia, Pablo Sprechmann, Alex Vitvitskyi, Daniel Guo, Bilal Piot, Steven Kapturowski, Olivier Tieleman, Martín Arjovsky, Alexander Pritzel, Andew Bolt, Charles Blundell
  - Key:  ICM+RND, different degrees of exploration/exploitation
  - ExpEnv: [Atari](https://github.com/openai/gym)
  
- [Agent57: Outperforming the atari human benchmark](https://arxiv.org/abs/2003.13350) *ICML 2020* 
  - Adrià Puigdomènech Badia, Bilal Piot, Steven Kapturowski, Pablo Sprechmann, Alex Vitvitskyi, Daniel Guo, Charles Blundell
  - Key:  parameterizes a family of policies, adaptive mechanism, state-action value function parameterization
  - ExpEnv: [Atari](https://github.com/openai/gym), [roboschool](https://github.com/openai/roboschool)

- [Neural Contextual Bandits with UCB-based Exploration](https://arxiv.org/pdf/1911.04462.pdf) *ICML 2020*
  - Dongruo Zhou, Lihong Li, Quanquan Gu
  - Key:  stochastic contextual bandit,  neural network-based random feature, near-optimal regret guarantee
  - ExpEnv: contextual bandits, UCI Machine Learning Repository, [MNIST](http://yann.lecun.com/exdb/mnist/)

- [Rank the Episodes: A Simple Approach for Exploration in Procedurally-Generated Environments](https://arxiv.org/abs/2101.08152) *ICLR 2021*
  - Daochen Zha, Wenye Ma, Lei Yuan, Xia Hu, Ji Liu
  - Key: procedurally-generated environments, episodic exploration score from both per-episode and long-term views
  - ExpEnv: [MiniGrid](https://github.com/Farama-Foundation/Minigrid), MiniWorld, [MuJoCo](https://github.com/openai/mujoco-py)

- [First return then explore](https://www.nature.com/articles/s41586-020-03157-9) *Nature 2021*
  - Adrien Ecoffet, Joost Huizinga, Joel Lehman, Kenneth O. Stanley, Jeff Clune
  - Key:  detachment and derailment, remembering states, returning to them, and exploring from them
  - ExpEnv: [Atari](https://github.com/openai/gym), pick-and-place robotics task

</details>


## Contributing
Our purpose is to provide a starting paper guide to who are interested in exploration methods in RL.
If you are interested in contributing, please refer to [HERE](CONTRIBUTING.md) for instructions in contribution.


## License
Awesome Exploration RL is released under the Apache 2.0 license.

<p align="right">(<a href="#top">Back to top</a>)</p>
