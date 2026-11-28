# 🧊 LogicCrystallizer 
**Deep Learning to Pure Boolean Logic Compiler via Progressive Freezing**

## 🚀 Overview
This project goes beyond conventional model quantization. It is an experimental pursuit of a fundamental mathematical lower bound: **"What is the absolute minimum number of logic gates (0s and 1s) required to perfectly solve a specific non-linear problem?"**

By leveraging **Continuous Relaxation** and **Progressive Freezing**, this algorithm compiles a black-box analog neural network into a 100% explainable, pure digital logic circuit (Symbolic Logic).

## ✨ Key Features
- **Continuous Relaxation:** Explores the optimal solution path through gradients in a smooth, continuous space using Sigmoid activations.
- **Progressive Snap & Freeze:** When a specific node's activation reaches a high-confidence threshold (e.g., > 0.98 or < 0.02), it collapses (snaps) into a perfect integer (-1, 0, 1) via a Step function. The gradients for these crystallized weights are then permanently frozen.
- **STE (Straight-Through Estimator):** Bypasses the non-differentiable nature of step functions, allowing backpropagation to solve a discrete optimization problem.
- **Symbolic Logic Extraction (WIP):** Translates the completely frozen network backbone into pure Boolean algebra formulas (IF/AND/OR).

## 📈 Milestones
- [x] **Phase 1: Core Algorithm Proof**
  - Implemented the progressive freezing algorithm for the XOR problem, successfully confirming convergence to a pure Binarized Neural Network (BNN).
- [ ] **Phase 2: Non-linear Expansion & Visualization**
  - Visualize the phase transition of decision boundaries from a continuous analog space to an orthogonal logic space using 2D toy datasets (e.g., `make_moons`).
- [ ] **Phase 3: White-box Logic Extractor**
  - Develop a translation module that backtraces the compiled weight matrix and outputs pure Boolean logic expressions.
- [ ] **Phase 4: Limitation Analysis & Workarounds**
  - Analyze the "Gradient Starvation" phenomenon caused by early-layer freezing in deeper networks, and implement workarounds such as Temperature Annealing.

## 💻 Tech Stack
- **Framework:** PyTorch
- **Core Techniques:** Custom `autograd.Function`, Quantization-Aware Training (QAT), Network Pruning

## 🧠 Why this matters?
This algorithm is a computational implementation of Occam's Razor. By compressing the intuition of deep learning—which relies on millions of real-number multiplications—into minimal, human-verifiable Symbolic Logic, it lays the groundwork for true **eXplainable AI (XAI)** and direct hardware-level compilation.