# Quantum Heart: A Hybrid Neural-Quantum ML Pipeline

The question I started with: **Can near-term quantum computers actually predict chronic heart disease better than classical models?** The answer is yes, but the path there was messier than I expected.

I built a hybrid quantum-classical pipeline, dealt with hardware noise, and hit a wall with something called Catastrophic Domain Shift — which is a formal name for "the model completely fell apart when I tested it on new data."

---

## The Domain Shift Problem

My Quantum Support Vector Classifier trained on the **Cleveland Clinic** dataset reached **89.87% accuracy**. I was pretty pleased. Then I ran the same model on **Statlog** (a different hospital's data) and got ~45%.

It hadn't learned to detect heart disease. It had learned the Cleveland dataset.

**What I did:** Merged both hospitals into a 567-patient pool. Built a PyTorch neural network to act as a "Learnable Angle Encoder" (NQE) — it compresses 13 raw clinical features into 6 rotation angles optimized for the quantum kernel. With those shared embeddings, accuracy came back up to **89.47% across both hospitals**. That's the number I actually trust.

---

## How the Pipeline Works

The master notebook runs 9 phases end to end:

1. **Data Prep** — scales clinical data to quantum rotation angles `[0, π]`
2. **Classical Baseline** — optimized SVM, 83.5%, the bar to clear
3. **Basic QSVM** — 6-qubit `ZZFeatureMap` with linear entanglement
4. **NISQ Noise + Mitiq ZNE** — simulates real hardware (1% depolarizing error), recovers signal via Zero-Noise Extrapolation
5. **Hybrid NQE** — trains the PyTorch encoder for better feature extraction
6. **Statistical Proof** — McNemar's test to confirm the result isn't noise
7. **Full Evaluation** — everything tested on the merged multi-source dataset

---

## Results

| Architecture | Test Condition | Accuracy | F1-Score |
| :--- | :--- | :---: | :---: |
| Classical SVM | Cleveland only | 83.54% | 0.846 |
| Hybrid NQE+QSVC | Cleveland only | 89.87% | 0.890 |
| Hybrid NQE+QSVC | **Zero-shot on Statlog** | 45.93% | 0.512 |
| **Hybrid NQE+QSVC** | **Universal (Mega-Dataset)** | **89.47%** | **0.880** |

The zero-shot Statlog result (45.93%) is the important one — it shows exactly why single-hospital training is a problem and why the merged dataset matters.

---

## Run It

```bash
pip install qiskit qiskit-machine-learning torch mitiq pandas seaborn scikit-learn
```

Open `Quantum_Hybrid_Pipeline.ipynb` and hit Run All. Quantum kernel computation takes some time, so give it time.
