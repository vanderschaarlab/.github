# [van der Schaar Lab](https://www.vanderschaar-lab.com/)



## Software libraries

Name | About | Repo | Cite
---- | ----- | ---- | ----
🧬 SeqMaestro | Autonomous, no-code hypothesis discovery for nucleotide sequences, combining the interpretable-by-design ML models and the creativity of LLM-driven feature generation, compatible with the agentic harness of your choice. | [seqmaestro](https://github.com/vanderschaarlab/seqmaestro) | [Citation]([https://arxiv.org/abs/2501.10321](https://arxiv.org/abs/2609.14882))
<img src="https://raw.githubusercontent.com/vanderschaarlab/climb/refs/heads/main/docs/assets/climb-logo-no-text.png" height=15> CliMB (& CliMB-DC) | An AI-powered, data-centric co-pilot that helps clinician scientists turn messy real-world clinical data into predictive models via guided, customisable data processing and modeling pipelines. | [climb](https://github.com/vanderschaarlab/climb) | [Citation](https://arxiv.org/abs/2501.10321)
<img src="https://raw.githubusercontent.com/vanderschaarlab/temporai/main/docs/assets/TemporAI_Logo_Icon.png" height=15> TemporAI | A Machine Learning-centric time-series library for medicine supporting tasks like: time-to-event (survival) analysis, treatment effects, and prediction. | [temporai](https://github.com/vanderschaarlab/temporai) | [Citation](https://github.com/vanderschaarlab/temporai/blob/main/CITATION.cff)
<img src="https://raw.githubusercontent.com/vanderschaarlab/synthcity/main/docs/logo.png" height=15> SynthCity | SynthCity is a powerful library for generating and evaluating synthetic data for privacy, fairness and data augmentation. | [synthcity](https://github.com/vanderschaarlab/synthcity) | [Citation](https://raw.githubusercontent.com/vanderschaarlab/synthcity/main/docs/logo.png)
📊 Interpretability Suite | A collection of Machine Learning interpretability methods - the methods aim to provide an insight into why a model has made a given prediction. | [interpretability](https://github.com/vanderschaarlab/interpretability) | ---
🏥 AutoPrognosis 2.0 | AutoPrognosis 2.0 is a framework that leverages the power of AutoML for tabular data in a flexible and interpretable way. | [autoprognosis](https://github.com/vanderschaarlab/autoprognosis) | [Citation](https://github.com/vanderschaarlab/autoprognosis#citing)



## Research by topic

### AutoML
Paper | Code | Journal/Conference
--- | --- | ---
[AutoPrognosis 2.0: Democratizing Diagnostic and Prognostic Modeling in Healthcare with Automated Machine Learning](https://arxiv.org/abs/2210.12090)| [Code](https://github.com/vanderschaarlab/autoprognosis) | _pending_, 2022
[HyperImpute: Generalized Iterative Imputation with Automatic Model Selection](https://arxiv.org/abs/2206.07769)  | [Code](https://github.com/vanderschaarlab/hyperimpute) | ICML 2022
[Clairvoyance: A Pipeline Toolkit for Medical Time Series](https://openreview.net/forum?id=xnC8YwKUE3k) | [Code](https://github.com/vanderschaarlab/clairvoyance) | ICLR 2021
[Temporal Quilting for Survival Analysis](http://proceedings.mlr.press/v89/lee19a.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/survivalquilts) | AISTATS 2019
[AutoPrognosis: Automated Clinical Prognostic Modeling via Bayesian Optimization with Structured Kernel Learning](https://icml.cc/Conferences/2018/Schedule?showEvent=2050) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/autoprognosis)  | ICML 2018
[Stepwise Model Selection for Sequence Prediction via Deep Kernel Learning](https://arxiv.org/abs/2001.03898) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/smsdkl) | AISTATS 2020


### Causal Inference
Paper | Code | Journal/Conference
--- | --- | ---
[MIRACLE: Causally-Aware Imputation via Learning Missing Data Mechanisms](https://neurips.cc/Conferences/2021/ScheduleMultitrack?event=27670)  | [Code](https://github.com/vanderschaarlab/MIRACLE) | NeurIPS 2021
[DECAF: Generating Fair Synthetic Data Using Causally-Aware Generative Networks](https://neurips.cc/Conferences/2021/ScheduleMultitrack?event=27552)  | [Code](https://github.com/vanderschaarlab/DECAF) | NeurIPS 2021
[CASTLE: Regularization via Auxiliary Causal Graph Discovery](https://arxiv.org/abs/2009.13180)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/castle) | NeurIPS 2020


### Data-centric AI & reliable ML
Paper | Code | Journal/Conference
--- | --- | ---
[Data-IQ: Characterizing subgroups with heterogeneous outcomes in tabular data](https://arxiv.org/abs/2210.13043) | [Code](https://github.com/vanderschaarlab/Data-IQ) | NeurIPS 2022
[Data-SUITE: Data-centric identification of in-distribution incongruous examples](https://proceedings.mlr.press/v162/seedat22a.html)  | [Code](https://github.com/vanderschaarlab/Data-SUITE) | ICML 2022

### Data imputation

Paper | Code | Journal/Conference
--- | --- | ---
[To Impute or not to Impute? Missing Data in Treatment Effect Estimation](https://arxiv.org/abs/2202.02096) | [Code](https://github.com/vanderschaarlab/mcm) | AISTATS 2023
[HyperImpute: Generalized Iterative Imputation with Automatic Model Selection](https://arxiv.org/abs/2206.07769)  | [Code](https://github.com/vanderschaarlab/hyperimpute) | ICML 2022
[MIRACLE: Causally-Aware Imputation via Learning Missing Data Mechanisms](https://neurips.cc/Conferences/2021/ScheduleMultitrack?event=27670)  | [Code](https://github.com/vanderschaarlab/MIRACLE) | NeurIPS 2021
[VIME: Extending the Success of Self- and Semi-supervised Learning to Tabular Domain](https://papers.nips.cc/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/vime) | NeurIPS 2020
[ASAC: Active Sensing using Actor-Critic Models](https://arxiv.org/abs/1906.06796)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/asac) | MLHC 2019
[GAIN: Missing Data Imputation using Generative Adversarial Nets](http://proceedings.mlr.press/v80/yoon18a.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/gain) | ICML 2018
[Deep Sensing: Active Sensing using Multi-directional Recurrent Neural Networks](https://openreview.net/forum?id=r1SnX5xCb)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/DeepSensing%20(MRNN)) | ICLR 2018

### Differential equations

Paper | Code | Journal/Conference
--- | --- | ---
[Continuous-Time Modeling of Counterfactual Outcomes Using Neural Controlled Differential Equations](https://proceedings.mlr.press/v162/seedat22b)  | [Code](https://github.com/vanderschaarlab/TE-CDE) | ICML 2022
[Neural Laplace: Learning diverse classes of differential equations in the Laplace domain](https://arxiv.org/abs/2206.04843)  | [Code](https://github.com/vanderschaarlab/NeuralLaplace) | ICML 2022
[Neural graphical modelling in continuous-time: consistency guarantees and algorithms](https://arxiv.org/abs/2105.02522)  | [Code](https://github.com/vanderschaarlab/Graphical-modelling-continuous-time) | ICLR 2022
[D-CODE: Discovering Closed-form ODEs from Observed Trajectories](https://openreview.net/forum?id=wENMvIsxNN) | [Code](https://github.com/vanderschaarlab/D-CODE-ICLR-2022) |  ICLR 2022
[Integrating Expert ODEs into Neural ODEs: Pharmacology and Disease Progression](https://papers.neurips.cc/paper/2021/hash/5ea1649a31336092c05438df996a3e59-Abstract.html)  | [Code](https://github.com/vanderschaarlab/Hybrid-ODE-NeurIPS-2021) | NeurIPS 2021
[Policy Analysis using Synthetic Controls in Continuous-Time](http://proceedings.mlr.press/v139/bellot21a/bellot21a.pdf) | [Code](https://github.com/vanderschaarlab/Synthetic-Controls-in-Continuous-Time/)  | ICML 2021

### Feature selection
Paper | Code | Journal/Conference
--- | --- | ---
[Composite Feature Selection Using Deep Ensembles ](https://openreview.net/forum?id=-9PV7GKwYpM) | [Code](https://github.com/vanderschaarlab/Composite-Feature-Selection) | NeurIPS 2022
[KnockoffGAN: Generating Knockoffs for Feature Selection using Generative Adversarial Networks](https://openreview.net/forum?id=ByeZ5jC5YQ)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/knockoffgan) | ICLR 2019
[ASAC: Active Sensing using Actor-Critic Models](https://arxiv.org/abs/1906.06796)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/asac) | MLHC 2019
[Deep Sensing: Active Sensing using Multi-directional Recurrent Neural Networks](https://openreview.net/forum?id=r1SnX5xCb)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/DeepSensing%20(MRNN)) | ICLR 2018


### Interpretability and Explainability

Paper | Code | Journal/Conference
--- | --- | ---
[Deep Generative Symbolic Regression](https://openreview.net/forum?id=o7koEEMA1bR)  | [Code](https://github.com/vanderschaarlab/DeepGenerativeSymbolicRegression) | ICLR 2023
[Concept Activation Regions: A Generalized Framework For Concept-Based Explanations](https://arxiv.org/abs/2209.11222)  | [Code](https://github.com/vanderschaarlab/CARs) | NeurIPS 2022
[Benchmarking Heterogeneous Treatment Effect Models through the Lens of Interpretability](https://arxiv.org/abs/2206.08363) | [Code](https://github.com/vanderschaarlab/ITErpretability) | NeurIPS 2022
[Label-Free Explainability for Unsupervised Models](https://arxiv.org/abs/2203.01928)  | [Code](https://github.com/vanderschaarlab/Label-Free-XAI) | ICML 2022
[Explaining Latent Representations with a Corpus of Examples](https://arxiv.org/abs/2110.15355)  | [Code](https://github.com/vanderschaarlab/Simplex) | NeurIPS 2021
[Explaining Time Series Predictions with Dynamic Masks](http://proceedings.mlr.press/v139/crabbe21a.html)  | [Code](https://github.com/vanderschaarlab/Dynamask/) | ICML 2021
[Learning outside the Black-Box: The pursuit of interpretable models](https://arxiv.org/abs/2011.08596)  | [Code](https://github.com/vanderschaarlab/Symbolic-Pursuit) | NeurIPS 2020
[Demystifying Black-box Models with Symbolic Metamodels](https://papers.nips.cc/paper/2019/hash/567b8f5f423af15818a068235807edc0-Abstract.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/symbolic_metamodeling) | NeurIPS 2019
[INVASE: Instance-wise Variable Selection using Neural Networks](https://openreview.net/forum?id=BJg_roAcK7) | [Code](https://github.com/vanderschaarlab/INVASE) | ICLR 2019

### Organ Transplantation Allocation
Paper | Code | Journal/Conference
--- | --- | ---
[Learning Queueing Policies for Organ Transplantation Allocation using Interpretable Counterfactual Survival Analysis](http://proceedings.mlr.press/v139/berrevoets21a/berrevoets21a.pdf) | [Code](https://github.com/vanderschaarlab/organsync/)  | ICML 2021
[Learning Matching Representations for Individualized Organ Transplantation Allocation](https://arxiv.org/abs/2101.11769) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/MatchingRep) | AISTATS 2021
[OrganITE: Optimal transplant donor organ offering using an individual treatment effect](https://vanderschaar-lab.com/papers/NeurIPS2020_OrganITE.pdf)  | [Code](https://github.com/vanderschaarlab/organsync/) | NeurIPS 2020



### Privacy-preserving ML & Synthetic data

Paper | Code | Journal/Conference
--- | --- | ---
[DOMIAS: Membership Inference Attacks against Synthetic Data through Overfitting Detection](https://arxiv.org/abs/2302.12580) | [Code](https://github.com/vanderschaarlab/DOMIAS) | AISTATS 2023
[SurvivalGAN: Generating Time-to-Event Data for Survival Analysis](https://arxiv.org/abs/2302.12749) | [Code](https://github.com/vanderschaarlab/survivalgan) | AISTATS 2023 
[Synthcity: facilitating innovative use cases of synthetic data in different data modalities](https://arxiv.org/abs/2301.07573) | [Code](https://github.com/vanderschaarlab/synthcity) | ---
[How Faithful is your Synthetic Data? Sample-level Metrics for Evaluating and Auditing Generative Models](https://arxiv.org/abs/2102.08921)  | [Code](https://github.com/vanderschaarlab/evaluating-generative-models) | ICML 2022
[DECAF: Generating Fair Synthetic Data Using Causally-Aware Generative Networks](https://neurips.cc/Conferences/2021/ScheduleMultitrack?event=27552)  | [Code](https://github.com/vanderschaarlab/DECAF) | NeurIPS 2021
[Generative Time-series Modeling with Fourier Flows](https://openreview.net/forum?id=PpshD0AXfA)  | [Code](https://github.com/vanderschaarlab/Fourier-flows/) | ICLR 2021
[Time-series Generative Adversarial Networks](https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/timegan) | NeurIPS 2019
[PATE-GAN: Generating Synthetic Data with Differential Privacy Guarantees](https://openreview.net/forum?id=S1zk9iRqF7) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/pategan) | ICLR 2019 
[Anonymization Through Data Synthesis Using Generative Adversarial Networks (ADS-GAN)](https://ieeexplore.ieee.org/document/9034117)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/adsgan) | IEEE 2018
[Differentially Private Bagging: Improved Utility and Cheaper Privacy than Subsample-and-Aggregate](https://papers.nips.cc/paper/2019/hash/5dec707028b05bcbd3a1db5640f842c5-Abstract.html) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/dpbag) | NeurIPS 2019 

### Reinforcement Learning

Paper | Code | Journal/Conference
--- | --- | ---
[Inverse Contextual Bandits: Learning How Behavior Evolves over Time](https://openreview.net/forum?id=xw04RdwI2kS) | [Code](https://github.com/vanderschaarlab/invconban) | ICML 2022
[Inverse Online Learning: Understanding Non-Stationary and Reactionary Policies](https://arxiv.org/abs/2203.07338)  | [Code](https://github.com/vanderschaarlab/inverse-online) | ICLR 2022
[Inferring Lexicographically-Ordered Rewards from Preferences](https://ojs.aaai.org/index.php/AAAI/article/view/20516)  | [Code](https://github.com/vanderschaarlab/lori) | AAAI 2022
[Invariant Causal Imitation Learning for Generalizable Policies](https://papers.nips.cc/paper/2021/file/204904e461002b28511d5880e1c36a0f-Paper.pdf)  | [Code](https://github.com/vanderschaarlab/Invariant-Causal-Imitation-Learning/tree/main) | NeurIPS 2021
[The Medkit-Learn(ing) Environment: Medical Decision Modelling through Simulation](https://arxiv.org/abs/2106.04240) | [Code](https://github.com/vanderschaarlab/medkit-learn) | NeurIPS 2021
[Closing the loop in medical decision support by understanding clinical decision-making: A case study on organ transplantation](https://neurips.cc/Conferences/2021/ScheduleMultitrack?event=26815)  | [Code](https://github.com/vanderschaarlab/iTransplant) | NeurIPS 2021
[Inverse Decision Modeling: Learning Interpretable Representations of Behavior](http://proceedings.mlr.press/v139/jarrett21a.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/ibrc) | ICML 2021
[Explaining by Imitating: Understanding Decisions by Interpretable Policy Learning](https://openreview.net/forum?id=unI5ucw_Jk)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/interpole) | ICLR 2021
[Scalable Bayesian Inverse Reinforcement Learning](https://openreview.net/pdf?id=4qR3coiNaIv)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/scalable-birl) | ICLR 2021
[Strictly Batch Imitation Learning by Energy-based Distribution Matching](https://arxiv.org/abs/2006.14154)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/edm) | NeurIPS 2020
[ASAC: Active Sensing using Actor-Critic Models](https://arxiv.org/abs/1906.06796)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/asac) | MLHC 2019


### Survival Analysis

Paper | Code | Journal/Conference
--- | --- | ---
SurvivalGAN: Generating Time-to-Event Data for Survival Analysis | [Code](https://github.com/vanderschaarlab/survivalgan) | AISTATS 2023 
[DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks](https://aaai.org/ocs/index.php/AAAI/AAAI18/paper/view/16160/15945)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/deephit) | AAAI 2018
[Deep Multi-task Gaussian Processes for Survival Analysis with Competing Risks](https://proceedings.neurips.cc/paper/2017/hash/861dc9bd7f4e7dd3cccd534d0ae2a2e9-Abstract.html) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/dgp_survival) | NIPS 2017

### Time Series analysis

Paper | Code | Journal/Conference
--- | --- | ---
[Conformal Time-series Forecasting](https://proceedings.neurips.cc/paper/2021/hash/312f1ba2a72318edaaa995a67835fad5-Abstract.html) | [Code](https://github.com/vanderschaarlab/conformal-rnn/tree/master) | NeurIPS 2021
[Explaining Time Series Predictions with Dynamic Masks](http://proceedings.mlr.press/v139/crabbe21a.html)  | [Code](https://github.com/vanderschaarlab/Dynamask/) | ICML 2021
[Generative Time-series Modeling with Fourier Flows](https://openreview.net/forum?id=PpshD0AXfA)  | [Code](https://github.com/vanderschaarlab/Fourier-flows/) | ICLR 2021
[Time Series Deconfounder: Estimating Treatment Effects over Time in the Presence of Hidden Confounders](http://proceedings.mlr.press/v119/bica20a.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/time_series_deconfounder) | ICML 2020
[Temporal Phenotyping using Deep Predicting Clustering of Disease Progression](http://proceedings.mlr.press/v119/lee20h.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/ac_tpc) | ICML 2020
[Time-series Generative Adversarial Networks](https://papers.nips.cc/paper/2019/hash/c9efe5f26cd17ba6216bbe2a7d26d490-Abstract.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/timegan) | NeurIPS 2019
[Dynamic-DeepHit: A Deep Learning Approach for Dynamic Survival Analysis with Competing Risks based on Longitudinal Data](https://ieeexplore.ieee.org/document/8681104)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/dynamic_deephit) | IEEE


### Treatment Effects

Paper | Code | Journal/Conference
--- | --- | ---
[To Impute or not to Impute? Missing Data in Treatment Effect Estimation](https://arxiv.org/abs/2202.02096) | [Code](https://github.com/vanderschaarlab/mcm) | AISTATS 2023
[Estimating Multi-cause Treatment Effects via Single-cause Perturbation](https://proceedings.neurips.cc/paper/2021/hash/c793b3be8f18731f2a4c627fb3c6c63d-Abstract.html)  | [Code](https://github.com/vanderschaarlab/Single-Cause-Perturbation-NeurIPS-2021/) | NeurIPS 2021
[SyncTwin: Treatment Effect Estimation with Longitudinal Outcomes](https://proceedings.neurips.cc/paper/2021/hash/19485224d128528da1602ca47383f078-Abstract.html)  | [Code](https://github.com/vanderschaarlab/SyncTwin-NeurIPS-2021) | NeurIPS 2021
[Really Doing Great at Estimating CATE? A Critical Look at ML Benchmarking Practices in Treatment Effect Estimation](https://openreview.net/pdf?id=FQLzQqGEAH)  | [Code](https://github.com/vanderschaarlab/CATENets/) | NeurIPS 2021
[On Inductive Biases for Heterogeneous Treatment Effect Estimation](https://arxiv.org/pdf/2106.03765.pdf)  | [Code](https://github.com/vanderschaarlab/CATENets/) | NeurIPS 2021
[Nonparametric Estimation of Heterogeneous Treatment Effects: From Theory to Learning Algorithms](https://arxiv.org/abs/2101.10943)  | [Code](https://github.com/vanderschaarlab/CATENets) | AISTATS 2021
[Estimating the Effects of Continuous-valued Interventions using Generative Adversarial Networks](https://arxiv.org/abs/2002.12326) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/scigan) | NeurIPS 2020 
[Time Series Deconfounder: Estimating Treatment Effects over Time in the Presence of Hidden Confounders](http://proceedings.mlr.press/v119/bica20a.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/time_series_deconfounder) | ICML 2020
[GANITE: Estimation of Individualized Treatment Effects using Generative Adversarial Nets](https://openreview.net/forum?id=ByKWUeWA-)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/ganite) | ICLR 2018
[Bayesian Inference of Individualized Treatment Effects using Multi-task Gaussian Processes](https://proceedings.neurips.cc/paper/2017/hash/6a508a60aa3bf9510ea6acb021c94b48-Abstract.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/causal_multitask_gaussian_processes_ite) | NIPS 2017
[Robust Recursive Partitioning for Heterogeneous Treatment Effects with Uncertainty Quantification](https://arxiv.org/abs/2006.07917) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/r2p-hte)  | NeurIPS 2020
[Learning Overlapping Representations for the Estimation of Individualized Treatment Effects](https://arxiv.org/abs/2001.04754)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/dklite) | AISTATS 2020
[Estimating Counterfactual Treatment Outcomes over Time through Adversarially Balanced Representations](https://openreview.net/forum?id=BJg866NFvB)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/counterfactual_recurrent_network) | ICLR 2020
[Gradient Regularized V-Learning for Dynamic Treatment Regimes](https://vanderschaar-lab.com/papers/NeurIPS2020_GRV.pdf)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/grv) | NeurIPS 2020
[Contextual Constrained Learning for Dose-Finding Clinical Trials](https://arxiv.org/abs/2001.02463) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/c3t_budgets) | AISTATS 2020 
[Limits of Estimating Heterogeneous Treatment Effects: Guidelines for Practical Algorithm Design ](http://proceedings.mlr.press/v80/alaa18a.html) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/causal_multitask_gaussian_processes_ite)  | ICML 2018
 
### Uncertainty estimation

Paper | Code | Journal/Conference
--- | --- | ---
[Conformal Time-series Forecasting](https://proceedings.neurips.cc/paper/2021/hash/312f1ba2a72318edaaa995a67835fad5-Abstract.html) | [Code](https://github.com/vanderschaarlab/conformal-rnn/tree/master) | NeurIPS 2021
[Frequentist Uncertainty in Recurrent Neural Networks via Blockwise Influence Functions](http://proceedings.mlr.press/v119/alaa20b.html) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/rnn-blockwise-jackknife) | ICML 2020
[Discriminative Jackknife: Quantifying Uncertainty in Deep Learning via Higher-Order Influence Functions](http://proceedings.mlr.press/v119/alaa20a.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/discriminative-jackknife) | ICML 2020
[RadialGAN: Leveraging multiple datasets to improve target-specific predictive models using Generative Adversarial Networks](http://proceedings.mlr.press/v80/yoon18b.html) | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/RadialGAN) | ICML 2018 
[Unlabelled Data Improves Bayesian Uncertainty Calibration under Covariate Shift](http://proceedings.mlr.press/v119/chan20a.html)  |  [Code](https://github.com/vanderschaarlab/transductive-dropout) | | ICML 2020


### Misc

Paper | Code | Journal/Conference
--- | --- | ---
[Scalable Bayesian Inverse Reinforcement Learning](https://openreview.net/pdf?id=4qR3coiNaIv)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/scalable-birl) | ICLR 2021
[When and How to Lift the Lockdown? Global COVID-19 Scenario Analysis and Policy Assessment using Compartmental Gaussian Processes](https://vanderschaar-lab.com/papers/NeurIPS2020_CGP.pdf)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/compartmental_gp) | NeurIPS 2020
[Unlabelled Data Improves Bayesian Uncertainty Calibration under Covariate Shift](http://proceedings.mlr.press/v119/chan20a.html)  | [Code](https://github.com/vanderschaarlab/transductive-dropout) | ICML 2020
[Learning Dynamic and Personalized Comorbidity Networks from Event Data using Deep Diffusion Processes](https://arxiv.org/abs/2001.02585)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/dynamic_disease_network_ddp) | AISTATS 2020
[Conditional Independence Testing using Generative Adversarial Networks](https://arxiv.org/abs/1907.04068)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/gcit) | NeurIPS 2019
[Attentive State-Space Modeling of Disease Progression](https://papers.nips.cc/paper/2019/hash/1d0932d7f57ce74d9d9931a2c6db8a06-Abstract.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/attentivess) | NeurIPS 2019
[Bayesian Inference of Individualized Treatment Effects using Multi-task Gaussian Processes](https://proceedings.neurips.cc/paper/2017/hash/6a508a60aa3bf9510ea6acb021c94b48-Abstract.html)  | [Code](https://github.com/vanderschaarlab/mlforhealthlabpub/tree/main/alg/causal_multitask_gaussian_processes_ite) | NIPS 2017

### Older work

For the monorepo with older research works, see https://github.com/vanderschaarlab/mlforhealthlabpub.
