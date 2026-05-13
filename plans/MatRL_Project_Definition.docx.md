**MatRL: Reinforcement Learning Environments for LLM-Based**

**Inorganic Materials Discovery**

Alfonso Mayuelas

*NLP Group, UC Santa Barbara & California NanoSystems Institute*

## **Motivation**

Applications of LLMs to materials discovery remains limited to one-shot generation approaches. Existing methods such as PLaID++ (Xu et al., 2025\) and CrystalLLM use supervised fine-tuning or direct preference optimization to generate crystal structures in a single pass, without the ability to iteratively refine proposals based on physical feedback. Meanwhile, reinforcement learning for molecular design (e.g., REINVENT, MolDQN) relies on non-LLM policies that cannot leverage the broad scientific knowledge encoded in pretrained language models. **No existing work combines gym-style multi-task RL environments with LLM agents and physics-based reward signals for inorganic materials science.**

## **Research Question**

*Can LLM agents, trained via reinforcement learning with computational reward signals, iteratively discover novel, thermodynamically stable inorganic materials more efficiently than one-shot generation baselines?* Furthermore, does incorporating intrinsic curiosity-driven exploration lead to broader and more diverse coverage of chemical space?

## **Proposed Approach**

We propose **MatRL**, a suite of four progressively complex RL environments for LLM agents in materials science. The core task is **inverse design**: given a target property specification, the agent iteratively proposes crystal structures (encoded in Wyckoff text representation) and receives reward feedback from CHGNet (Deng et al., 2023), a fast and reliable MLIP. The agent operates in a ReAct-style loop: reason about the current state, propose a structure, and receive a reward based on thermodynamic stability (formation energy, distance to convex hull). A secondary evaluator (MACE-MP-0; Batatia et al., 2023\) is used to prevent reward hacking.

The four tasks increase in complexity: (1) stability-targeted inverse design, (2) property-targeted design (e.g., bandgap, conductivity), (3) multi-property Pareto search navigating tradeoffs, and (4) synthesis route planning using text-mined reaction datasets (Kononova et al., 2019). We train a Qwen3-4B model using GRPO, with additional intrinsic curiosity rewards to encourage exploration of underrepresented regions of chemical space. Evaluation follows the S.U.N. (Stable, Unique, Novel) metric and the Discovery Acceleration Factor from Matbench Discovery (Riebesell et al., 2025).

Additionally: Include tools for the agent, like a material database with energy, and other related properties. And then some tools for crystal modification, etc.  
Important: Include some novelty and uniqueness in the reward. 

## **Expected Contributions**

This project bridges NLP and materials science by creating the first open-source, gym-style RL environment suite specifically designed for LLM agents in inorganic materials discovery. We expect to demonstrate that multi-step RL with physics-based feedback outperforms one-shot generation approaches in sample efficiency and novelty of discovered materials, and that curiosity-driven exploration yields more diverse coverage of the chemical space.

## 

## **References**

Batatia, I., et al. (2023). MACE-MP-0: A Universal Neural Network Interatomic Potential. arXiv:2401.00096.

Deng, B., et al. (2023). CHGNet as a Pretrained Universal Neural Network Potential for Charge-Informed Atomistic Modelling. Nature Machine Intelligence, 5, 1031–1041.

Kononova, O., et al. (2019). Text-mined dataset of inorganic materials synthesis recipes. Scientific Data, 6(1), 203\.

Riebesell, J., et al. (2025). Matbench Discovery — An evaluation framework for machine learning crystal stability prediction. Nature Machine Intelligence.

**Xu, C., et al. (2025). PLaID++: Crystal Structure Generation with Preference Optimization. arXiv:2509.07150.** 	🡨 This is the most relevant related work

Shuyi’s questions

1. Do we want to have relaxation as part of the RL training? → Take it out from the equation  
2. First reward to improve: Stability (problem is that the   
3. \[Open Prolem\] Diffusion models are very good at this (MetaGen). So we need to find a selling point for this approach.