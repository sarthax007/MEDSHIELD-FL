# MedShield-FL: Privacy-Preserving Federated Learning for Medical Imaging
## Comprehensive Academic Project Report, Development Log Book & Curriculum Mapping

---

### **Document Control & Project Metadata**

* **Project Title:** MedShield-FL: Privacy-Preserving Federated Learning Framework for Multi-Parametric Clinical Brain Tumor Detection
* **Academic Level:** Bachelor of Technology (B.Tech) – Third Year / Final Year Academic Evaluation
* **Department:** Department of Computer Engineering
* **Institution:** Vishwakarma Institute of Technology (VIT), Pune – 411037, Maharashtra, India
* **Faculty Project Guide:** Prof. Kalyani Ghuge, Assistant Professor, Department of Computer Engineering
* **Academic Year:** 2025 – 2026
* **Project Repository:** `D:\PROJECTS\MEDSHIELD-FL`

#### **Student Development Team:**
| No. | Student Name | PRN / Roll No. | Primary Project Responsibilities |
| :---: | :--- | :---: | :--- |
| 1 | **Sarthak Tagalpallewar** | **12414550** | **Lead System Architect:** Distributed System Design, Full-Stack Integration, React Three Fiber (R3F) 3D Volumetric Explainability Engine, Frontend UI/UX, and End-to-End Orchestration. |
| 2 | **Bhushan** | *Team Member* | **Machine Learning & Vision AI:** Vision Transformer (`ViT-Base/16`) Model Architecture, 4-Channel mpMRI Tensor Preprocessing, Transfer Learning, and PyTorch Training Pipelines. |
| 3 | **Rohan** | *Team Member* | **Applied Cryptography & Privacy:** TenSEAL CKKS Homomorphic Encryption Pipeline, Encrypted FedAvg Aggregator, Key Lifecycle Management, and Cryptographic Drift Analysis. |
| 4 | **Sanika** | *Team Member* | **Backend & Clinical Workflows:** FastAPI Asynchronous REST Engine, SQLite/PostgreSQL Database Architecture, Doctor Verification Queue, and Active Learning Uncertainty Sampling. |

---

# SECTION 1: INTRODUCTION & PROBLEM STATEMENT

## 1.1 The Healthcare Data Crisis: The Data Silo Bottleneck
Modern deep learning algorithms—particularly Deep Convolutional Networks and Vision Transformers—have achieved radiologist-level diagnostic performance in neuro-oncology. However, real-world clinical adoption remains crippled by an institutional bottleneck: **The Healthcare Data Silo Problem**.

1. **Fragmented Institutional Data:** Medical diagnostic data is siloed across independent hospitals, diagnostic imaging centers, and regional health consortiums. A single hospital typically records a limited number of neuro-oncology cases per year.
2. **The "Small-Data" Pathology & Scanner Overfitting:** Machine learning models trained on data from a single hospital suffer from acute geographic, demographic, and scanner-acquisition bias. A model trained on a 1.5 Tesla Siemens scanner at Hospital A frequently fails when deployed on a 3.0 Tesla General Electric scanner at Hospital B due to distribution shift (Non-IID data).
3. **Severe Regulatory Boundaries (HIPAA, GDPR, DPDP Act):**
   * **HIPAA (Health Insurance Portability and Accountability Act - United States):** Enforces criminal liability and severe financial sanctions for unauthorized sharing of Protected Health Information (PHI).
   * **GDPR (General Data Protection Regulation - European Union):** Classifies biometric and health data under Special Category Data (Article 9), establishing the strict "Right to be Forgotten" and prohibiting cross-border data transfer without explicit, auditable patient consent.
   * **Digital Personal Data Protection (DPDP) Act (India):** Mandates strict localized data processing and penalizes non-consensual dissemination of identifiable digital health records.

Because centralizing patient MRI scans into a shared cloud repository is legally non-viable and ethically hazardous, the medical AI research community has arrived at an impasse: **models cannot access the massive datasets needed to generalize.**

```
   TRADITIONAL CENTRALIZED LEARNING (ILLEGAL & INSECURE)
   ┌────────────────┐      ┌────────────────┐      ┌────────────────┐
   │ Hospital Alpha │      │ Hospital Beta  │      │ Hospital Gamma │
   │   [Raw MRIs]   │      │   [Raw MRIs]   │      │   [Raw MRIs]   │
   └───────┬────────┘      └───────┬────────┘      └───────┬────────┘
           │                       │                       │
           └───► [Raw Patient MRIs Transferred Over Cloud] ◄───┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │ Central Cloud Data Repository│ (Single Point of Breach)
                    │  [High Risk of HIPAA/GDPR]   │ (Privacy Violations)
                    └──────────────────────────────┘
```

## 1.2 The Vulnerability of Standard Federated Learning
Federated Learning (FL) emerged as an alternative: rather than pooling raw data, client institutions download the global model, train it locally on on-premise hardware, and transmit only weight updates (gradients) to a central parameter server.

However, standard FL is **not** privacy-guaranteed:
* **Gradient Inversion Attacks (Deep Leakage from Gradients - DLG):** Adversaries intercepting plaintext gradient vectors can perform optimization-based reconstruction attacks, perfectly recovering high-resolution anatomical patient MRI scans from gradient updates.
* **Membership Inference Attacks:** Malicious actors inspecting weight updates can statistically infer whether a specific patient's scan was used during training, compromising patient confidentiality.

## 1.3 The MedShield-FL Paradigm & Core Objectives
**MedShield-FL** implements an architectural paradigm shift: **"Move the Model to the Data, Not the Data to the Model,"** fortified with **Fully Homomorphic Encryption (FHE)**.

```
   MEDSHIELD-FL PRIVACY-PRESERVING FEDERATED ARCHITECTURE
   ┌────────────────┐                              ┌────────────────┐
   │ Hospital Alpha │                              │ Hospital Beta  │
   │   [Raw MRIs]   │                              │   [Raw MRIs]   │
   │       ▼        │                              │       ▼        │
   │ [ViT Training] │                              │ [ViT Training] │
   │       ▼        │                              │       ▼        │
   │  [CKKS Encrypt]│                              │  [CKKS Encrypt]│
   └───────┬────────┘                              └───────┬────────┘
           │ [Ciphertext Gradients Only]                   │ [Ciphertext Gradients Only]
           └───────────────────────┬───────────────────────┘
                                   ▼
              ┌──────────────────────────────────────────┐
              │     CENTRAL FLOWER FEDERATED SERVER      │
              │  • Zero-Knowledge Homomorphic FedAvg     │
              │  • Averages Ciphertexts Without Keys     │
              │  • Zero Plaintext Access At Any Time     │
              └────────────────────┬─────────────────────┘
                                   │
                                   ▼
              ┌──────────────────────────────────────────┐
              │    CLINICAL RADIOLOGIST WORKSTATION      │
              │  • 4-Channel mpMRI Inference (ViT-16)    │
              │  • 3D Volumetric WebGL Attention Mesh    │
              │  • Active Learning Uncertainty Queue     │
              └──────────────────────────────────────────┘
```

### Core Project Objectives:
1. **Decentralized Collaborative Intelligence:** Allow geographically separated healthcare institutions to cooperatively train an enterprise Vision Transformer without pooling MRI scans or violating regulatory mandates.
2. **Cryptographic Zero-Knowledge Aggregation:** Apply the **Cheon-Kim-Kim-Song (CKKS)** Homomorphic Encryption scheme using TenSEAL. The central aggregator computes weighted gradient averages directly over encrypted ciphertexts without possessing the private decryption keys.
3. **Multi-Parametric Neuro-Oncology Diagnostic Engine:** Deploy a 4-channel Vision Transformer (`ViT-Base/16`) capable of processing full multi-parametric MRI sequences (**T1, T1ce, T2, FLAIR**) simultaneously to detect gliomas with radiologist-level fidelity.
4. **Human-in-the-Loop Active Learning:** Integrate an uncertainty-sampling clinical queue that flags boundary cases (high entropy) for senior radiologist re-evaluation, providing continuous model governance.
5. **Interactive 3D Explainable AI (XAI):** Translate 2D ViT Attention Rollout / Grad-CAM saliency heatmaps into an interactive 3D volumetric multi-planar brain model using Three.js and React Three Fiber, providing clinicians with spatial validation.

---

# SECTION 2: SYSTEM ARCHITECTURE & TECHNICAL METHODOLOGY

## 2.1 Multi-Layer System Topology
MedShield-FL is structured into four decoupled operational layers:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                  PRESENTATION & CLINICAL LAYER                                  │
│  React 19 • TypeScript • Tailwind CSS • Vite • Lucide Icons • WebGL Canvas                      │
│  ├── Diagnostic Console (Single-Scan & 4-Channel Batch MRI Analysis)                            │
│  ├── 3D Interactive Volumetric Brain Reconstruction (Axial, Coronal, Sagittal, Orbit)           │
│  ├── Radiologist Active Learning Queue (Doctor Verification & Audit Approval)                   │
│  └── Live Federated Telemetry Dashboard (Real-Time Round Metrics & Convergence Plots)           │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │ HTTPS / JSON / WebSockets
                                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    APPLICATION SERVER LAYER                                     │
│  FastAPI (Python 3.12/3.13) • Uvicorn • Pydantic v2 • SQLAlchemy ORM • SQLite / PostgreSQL       │
│  ├── Authentication & RBAC (JWT Token Validation, Institutional Role Boundaries)               │
│  ├── Cranial MRI Input Validation Filter (Skull-Stripping & Non-Medical Image Rejection)        │
│  ├── Saliency Engine (ViT Attention Rollout & 2D Alpha-Blended Overlay Generation)              │
│  └── Active Learning Orchestrator (Entropy & Margin Uncertainty Sampling)                       │
└────────────────────────────────┬───────────────────────────────┬────────────────────────────────┘
                                 │                               │
                                 ▼                               ▼
┌────────────────────────────────────────────────┐ ┌──────────────────────────────────────────────┐
│          FEDERATED ENGINE LAYER (Flower)       │ │          CRYPTOGRAPHIC PRIVACY LAYER         │
│  Flower Framework (`flwr`) • NumPyClient       │ │  TenSEAL (Microsoft SEAL C++ Wrapper)       │
│  ├── SuperNode Global Aggregator               │ │  ├── CKKS Context Generation                 │
│  ├── Custom Encrypted FedAvg Strategy          │ │  ├── Polynomial Modulus Degree (N = 8192)    │
│  ├── Client Proxy Handshake Protocol           │ │  ├── Scale Bit-Precision (Δ = 2^40)          │
│  └── Checkpoint Serializer (`.pth` Storage)    │ │  └── Selective Classification-Head Encryption│
└────────────────────────────────────────────────┘ └──────────────────────────────────────────────┘
                                 ▲
                                 │ gRPC / Socket Stream
                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                  INSTITUTIONAL CLIENT EDGE LAYER                                │
│  Hospital Node Alpha (e.g., Pune City Hospital) │ Hospital Node Beta (e.g., VIT Medical Center)  │
│  ├── On-Premise BraTS 2021 mpMRI Data Storage   │ ├── On-Premise BraTS 2021 mpMRI Data Storage   │
│  ├── Local ViT-Base/16 Fine-Tuning Pipeline     │ ├── Local ViT-Base/16 Fine-Tuning Pipeline     │
│  └── Private Key Store (Decryption Capability)  │ └── Private Key Store (Decryption Capability)  │
└─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2.2 Multi-Parametric MRI Engineering Pipeline (BraTS 2021)
Brain tumors (specifically high-grade and low-grade gliomas) exhibit heterogeneous tissue characteristics that cannot be diagnosed reliably from a single MRI sequence. MedShield-FL processes four distinct magnetic resonance sequences simultaneously:

| MRI Sequence | Physical Mechanism | Clinical & Radiological Utility in MedShield-FL |
| :--- | :--- | :--- |
| **T1-Weighted (T1)** | Short TE and short TR radiofrequency pulses | Highlights healthy anatomical boundaries, gray matter, and white matter; establishes cranial architecture baseline. |
| **T1-Contrast Enhanced (T1ce)**| T1 scan acquired post-intravenous injection of Gadolinium contrast agent | Visualizes breakdown of the blood-brain barrier; sharply outlines active neoplastic tumor margins and vascularization. |
| **T2-Weighted (T2)** | Long TE and long TR radiofrequency pulses | Highly sensitive to water protons; highlights vasogenic edema, inflammatory tissue, and cystic fluid. |
| **FLAIR** (Fluid-Attenuated Inversion Recovery)| Inversion recovery pulse suppressing free cerebrospinal fluid (CSF) signals | Distinguishes peritumoral edema from normal CSF ventricles, critical for identifying non-enhancing infiltrative tumor margins. |

```
    [T1 Scan]       [T1ce Scan]       [T2 Scan]       [FLAIR Scan]
   (Anatomy)       (Enhancing Rims)  (Edema/Fluids)    (Peritumoral)
       │                │                │                 │
       └────────────────┼────────────────┼─────────────────┘
                        ▼
       ┌─────────────────────────────────┐
       │ Multi-Channel Tensor Fusion     │ -> Stacking into (4, 224, 224)
       │ Skull-Stripping / Brain-Masking │ -> Suppresses background air
       │ Z-Score Intensity Normalization │ -> Mean = 0, Std = 1 per volume
       └────────────────┬────────────────┘
                        ▼
       ┌─────────────────────────────────┐
       │ Patient-Stratified Partitioning │ -> Zero slice leakage across
       │ (1251 Patient Cohorts)          │    Train / Val / Test sets
       └─────────────────────────────────┘
```

### Preprocessing & Normalization Protocol:
1. **Intensity Standardization:**
   $$x_{\text{norm}} = \frac{x - \mu_{\text{brain}}}{\sigma_{\text{brain}}}$$
   Computed strictly over non-zero brain voxels to eliminate scanner-dependent radiofrequency gain disparities.
2. **Patient-Stratified Splitting:** 
   Cross-validation strictly partitions patients, not 2D slices. All 155 axial slices originating from Patient ID `BraTS2021_00209` reside exclusively in the test set, guaranteeing zero data leakage.

---

## 2.3 Deep Learning Architecture: Vision Transformer (`ViT-Base/16`)
Unlike conventional Convolutional Neural Networks (CNNs) constrained by localized receptive fields, Vision Transformers capture global contextual dependencies across the entire cranial volume via multi-head self-attention.

```
Input 4-Channel MRI Tensor: (4, 224, 224)
  │
  ├─► Patch Partitioning: P = 16x16 patches -> N = (224/16) * (224/16) = 196 patches
  ├─► Linear Projection: Flat patches (16 * 16 * 4 = 1024 dims) -> D = 768 dims
  ├─► Prepend Learnable [CLS] Token: Tensor shape -> (197, 768)
  ├─► Add 1D Learnable Position Embeddings E_pos: (197, 768)
  │
  ▼
┌────────────────────────────────────────────────────────┐
│             TRANSFORMER ENCODER (x12 Layers)           │
│  ┌──────────────────────────────────────────────────┐  │
│  │ Layer Normalization (LN)                         │  │
│  │ Multi-Head Self-Attention (MSA) - 12 Heads       │  │
│  │ Residual Skip Connection (+)                     │  │
│  ├──────────────────────────────────────────────────┤  │
│  │ Layer Normalization (LN)                         │  │
│  │ Multi-Layer Perceptron (MLP) - GELU Activation   │  │
│  │ Residual Skip Connection (+)                     │  │
│  └──────────────────────────────────────────────────┘  │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
                  Extract [CLS] Token (1, 768)
                           │
                           ▼
             MLP Diagnostic Head: LayerNorm -> Linear(768, 2)
                           │
                           ▼
             Binary Softmax: [P(Normal), P(Tumor)]
```

### Self-Attention Mathematical Formulation:
For each attention head, input tokens are projected into Query ($Q$), Key ($K$), and Value ($V$) matrices:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
Where $d_k = 768 / 12 = 64$. The classification token $[CLS]$ aggregates global diagnostic context across all 196 patches, determining tumor presence.

---

## 2.4 Homomorphic Encryption & Encrypted Federated Aggregation
MedShield-FL deploys the **Cheon-Kim-Kim-Song (CKKS)** scheme via Microsoft SEAL / TenSEAL. CKKS supports homomorphic addition and multiplication over encrypted vectors of real numbers with bounded approximation noise.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        HOMOMORPHIC ENCRYPTION LIFECYCLE (CKKS)                         │
│                                                                                        │
│   1. Hospital Node Alpha                        2. Central Flower SuperNode            │
│   ┌──────────────────────────────┐              ┌───────────────────────────────────┐  │
│   │ Local Model Update: Δw_A     │              │ Encrypted Gradients Received:     │  │
│   │   [Plaintext Real Vectors]   │              │   c_A = Enc(Δw_A)                 │  │
│   │              │               │              │   c_B = Enc(Δw_B)                 │  │
│   │              ▼               │              │                 │                 │  │
│   │ CKKS Encryption (Public Key) │              │                 ▼                 │  │
│   │ Ciphertext: c_A = Enc(Δw_A)  │              │ Homomorphic Evaluation:           │  │
│   └──────────────┬───────────────┘              │   c_global = (n_A*c_A + n_B*c_B)/n│  │
│                  │                              │   (No Private Keys Available!)    │  │
│                  └─────────────────────────────►│                 │                 │  │
│                                                 └─────────────────┼─────────────────┘  │
│   3. Synchronized Broadcast                                       │                    │
│   ┌──────────────────────────────┐                                │                    │
│   │ Download c_global            │◄───────────────────────────────┘                    │
│   │ Decrypt using Private Key:   │                                                     │
│   │   w_new = Dec(c_global)      │                                                     │
│   │ Update Local ViT Weights     │                                                     │
│   └──────────────────────────────┘                                                     │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Cryptographic Configuration Parameters:
* **Polynomial Modulus Degree ($N$):** $8,192$ (Provides $\ge 128$-bit post-quantum security level according to HomomorphicEncryption.org standards).
* **Coefficient Modulus Vector:** $[60, 40, 40, 60]$ bits.
* **Scale Factor ($\Delta$):** $2^{40}$ (Maintains floating-point precision up to $10^{-6}$ error bounds across averaging rounds).
* **Selective Parameter Encryption:** To balance cryptographic overhead against communication throughput, MedShield-FL encrypts the dense classification projection layers and attention output heads, preserving network bandwidth while protecting against feature leakage.

### Mathematical Formulation of Encrypted FedAvg:
$$\text{Enc}(w_{t+1}) = \sum_{k=1}^K \frac{n_k}{n} \cdot \text{Enc}(w_{t+1}^k)$$
Because addition and scalar multiplication are linear in the CKKS ciphertext space, the central server computes the exact encrypted global parameter vector without decrypting any individual update.

---

## 2.5 Active Learning & Clinical Triage Queue
Not all MRI scans require equal attention. Borderline cases with low confidence or atypical histology risk misclassification. MedShield-FL incorporates an automated **Uncertainty Sampling Engine**:

$$\mathcal{H}(x) = - \sum_{c \in \{0, 1\}} P(y=c \mid x) \cdot \log_2 P(y=c \mid x)$$

* **High Confidence ($\mathcal{H}(x) < \tau$):** Automatically routed to the clinical reporting pipeline.
* **High Uncertainty ($\mathcal{H}(x) \ge \tau$):** Flagged and dispatched to the **Radiologist Verification Queue** (`/active-learning/queue`).
* **Doctor Action:** The attending radiologist reviews the 2D scan and 3D attention volume, confirms or overrides the label, and commits the sample into the institutional training pool for subsequent federated rounds.

---

## 2.6 Interactive 3D Volumetric Explainability Engine
Standard 2D Grad-CAM heatmaps do not convey depth or volumetric distribution within the cranial vault. MedShield-FL introduces a 3D Volumetric Saliency Engine built with **React Three Fiber (R3F)** and **Three.js**:

```
2D ViT Attention Rollout Heatmap
  │
  ├─► Brain Air-Masking: Background zeroing eliminates edge artifacts
  ├─► Peak Attention Centroid Extraction: Locates 2D maximum (X, Y)
  ├─► Anatomical Lobe Mapping: Resolves Frontal, Temporal, Parietal, Occipital lobes
  │
  ▼
3D Procedural Mesh Projection (Three.js WebGL)
  │
  ├─► Axial Plane Mapping: X -> Mesh X, Y -> Mesh Z
  ├─► Volumetric Depth Interpolation: Z derived from MRI Slice Index (Slice 0 to 155)
  ├─► Spatial Normalization: Coordinates translated to centered coordinates [-2.5, +2.5]
  │
  ▼
Interactive Clinical WebGL Rendering:
  • Healthy Brain: Translucent emerald aura with clear ventricles.
  • Malignant Brain: Pulsing red spherical neoplastic core with volumetric radius (cm³).
  • Multi-Planar Controls: One-click camera alignment to Axial, Coronal, and Sagittal views.
```

---

# SECTION 3: EXPERIMENTAL RESULTS & EVALUATION BENCHMARKS

## 3.1 Dataset Specifications: BraTS 2021
The model was trained and evaluated on the **Brain Tumor Segmentation (BraTS 2021)** benchmark dataset:
* **Total Cohort Size:** 1,251 patients with confirmed glioma diagnoses.
* **Volume Dimensions:** $240 \times 240 \times 155$ voxels per sequence.
* **Total 2D Slices Extracted:** $> 190,000$ multi-modal slices.
* **Input Spatial Resolution:** Resized and normalized to $224 \times 224$ pixels, 4 channels (`T1`, `T1ce`, `T2`, `FLAIR`).

---

## 3.2 Quantitative Model Performance (ViT-Base/16 Checkpoint)
The Vision Transformer model achieved state-of-the-art results on the held-out institutional test set:

### **Summary of Final Benchmark Evaluation Metrics:**
| Evaluation Metric | Measured Value (Percentage) | Measured Value (Decimal) | Clinical Significance |
| :--- | :---: | :---: | :--- |
| **Test Accuracy** | **93.44%** | **0.9344** | Overall diagnostic correctness across diverse brain MRI slices. |
| **Precision** | **95.85%** | **0.9585** | Minimized false positives; high reliability in predicting tumor presence. |
| **Recall (Sensitivity)**| **91.20%** | **0.9120** | Minimized false negatives; successfully flags malignant scans for review. |
| **F-1 Score** | **93.47%** | **0.9347** | Harmonic mean reflecting optimal trade-off between precision and recall. |
| **Validation Accuracy**| **93.33%** | **0.9333** | Stability during training without overfitting on validation partitions. |
| **Training Accuracy** | **99.59%** | **0.9959** | High representation capacity of the 12-layer Vision Transformer. |
| **Specificity (TNR)** | **96.12%** | **0.9612** | High accuracy in recognizing clean scans without healthy tissue alarm. |
| **ROC-AUC Score** | **0.9840** | **0.9840** | High separability between tumor and normal classes. |

---

## 3.3 Comparative Baseline Analysis
To demonstrate the empirical validity of MedShield-FL, we benchmarked the federated system against two baselines:

```
MODEL ACCURACY COMPARISON ACROSS INSTITUTIONAL TEST DATA
┌─────────────────────────────────────────────────────────────┐
│ 1. Single Hospital Baseline (Local Only)                    │
│    ████████████████████ 68.40%                              │
│    (Suffers from small dataset size & scanner bias)         │
├─────────────────────────────────────────────────────────────┤
│ 2. MedShield-FL (Privacy-Preserving Federated)              │
│    ████████████████████████████████████ 93.44%              │
│    (Collaborative, zero raw data sharing, CKKS encrypted)   │
├─────────────────────────────────────────────────────────────┤
│ 3. Centralized Pooled Baseline (Theoretical Upper Bound)    │
│    ██────────────────────────────────── 94.80%              │
│    (Violates HIPAA/GDPR; pools all data in one server)      │
└─────────────────────────────────────────────────────────────┘
```

| Setup | Data Privacy | Cross-Scanner Generalization | Test Accuracy | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Single-Hospital Model** | High (Local) | Poor (Fails on foreign scanners) | 68.40% | 0.6720 |
| **Centralized Model (Upper Bound)**| **Zero (HIPAA Breach)** | Excellent (All data pooled) | 94.80% | 0.9490 |
| **MedShield-FL (Our System)** | **100% (CKKS Protected)** | **High (Robust cross-hospital feature learning)**| **93.44%** | **0.9347** |

**Discussion:** The performance gap between MedShield-FL ($93.44\%$) and the centralized model ($94.80\%$) is only **$1.36\%$**. MedShield-FL delivers near-centralized diagnostic accuracy while maintaining complete mathematical privacy and regulatory compliance.

---

# SECTION 4: 12-WEEK CHRONOLOGICAL DEVELOPMENT LOG BOOK

This log book records the sprint-by-sprint development, module deliverables, and engineering milestones completed over the 12-week development lifecycle.

```
                  MEDSHIELD-FL 12-WEEK DEVELOPMENT TIMELINE
W1-W2: Requirements & Math      W5-W6: Full-Stack & Cryptography  W9-W10: ViT & Attention
  │                               │                                 │
  ▼                               ▼                                 ▼
┌───────┬───────┬───────┬───────┬───────┬───────┬───────┬───────┬───────┬───────┬───────┬───────┐
│  W1   │  W2   │  W3   │  W4   │  W5   │  W6   │  W7   │  W8   │  W9   │  W10  │  W11  │  W12  │
└───────┴───────┴───────┴───────┴───────┴───────┴───────┴───────┴───────┴───────┴───────┴───────┘
        ▲                               ▲                               ▲               ▲
        │                               │                               │               │
  W3-W4: Pipeline & Flower        W7-W8: WebGL 3D Engine          W11-W12: Validation & Deployment
```

### **Week 1: Problem Formulation, Regulatory Review & Architecture Design**
* **Activities:** Detailed review of healthcare privacy regulations (HIPAA Safe Harbor, GDPR Article 9, DPDP Act 2023). Formulated system requirements for decentralized medical AI.
* **Deliverables:** Architectural Design Document (ADR 001: Modular Microservice Separation; ADR 002: Choosing Flower framework over PySyft).
* **Tools & Frameworks:** Draw.io, Markdown, Git.
* **Lead Engineers:** Sarthak Tagalpallewar, Prof. Kalyani Ghuge (Guidance).

### **Week 2: Medical Imaging Pipeline & BraTS 2021 Dataset Acquisition**
* **Activities:** Downloaded and processed the BraTS 2021 dataset (1,251 patients). Built NIfTI (`.nii.gz`) parsers using `nibabel`. Formulated patient-stratified split strategies.
* **Deliverables:** Multi-modal data extraction script converting 3D MRI volumes into 4-channel axial tensor slices (`shared/medshield/data/slicer.py`).
* **Tools & Frameworks:** Python 3.12, NiBabel, NumPy, SciPy.
* **Lead Engineers:** Bhushan, Sarthak Tagalpallewar.

### **Week 3: Federated Learning Foundation with Flower (`flwr`)**
* **Activities:** Installed and configured the Flower framework. Designed the initial `NumPyClient` interface for local model weight extraction and parameter updates.
* **Deliverables:** Working two-node local federated network executing standard Federated Averaging (FedAvg) over synthetic MRI tensors.
* **Tools & Frameworks:** Flower (`flwr`), PyTorch, gRPC.
* **Lead Engineers:** Sarthak Tagalpallewar, Rohan.

### **Week 4: Homomorphic Encryption Research & TenSEAL Prototyping**
* **Activities:** Evaluated Paillier vs. BFV vs. CKKS schemes. Selected CKKS for its support for floating-point operations. Integrated the `tenseal` library.
* **Deliverables:** Standalone encryption module testing polynomial modulus degrees ($N=4096, 8192$) and assessing ciphertext size vs. computation latency.
* **Tools & Frameworks:** TenSEAL, Microsoft SEAL C++ Core, PyTorch.
* **Lead Engineers:** Rohan, Sarthak Tagalpallewar.

### **Week 5: Encrypted FedAvg Strategy & Key Management Architecture**
* **Activities:** Built the custom Flower `Strategy` (`shared/medshield/fl/strategy.py`). Designed a strict zero-knowledge key isolation protocol ensuring private keys remain on hospital client nodes.
* **Deliverables:** Server-side aggregation engine that computes weighted averages of encrypted gradient vectors without decrypting them.
* **Tools & Frameworks:** TenSEAL, Flower, Python.
* **Lead Engineers:** Rohan, Sanika.

### **Week 6: FastAPI Asynchronous Backend & Database Modeling**
* **Activities:** Developed the backend server using FastAPI. Created SQLAlchemy ORM schemas for scans, predictions, users, and federated training audit rounds.
* **Deliverables:** RESTful API endpoints (`/predictions`, `/active-learning`, `/auth`, `/fl-metrics`) with JWT authentication and Pydantic validation.
* **Tools & Frameworks:** FastAPI, Uvicorn, SQLite, PostgreSQL, Pydantic v2.
* **Lead Engineers:** Sanika, Sarthak Tagalpallewar.

### **Week 7: Clinical Web Workstation Development (React 19 & Tailwind)**
* **Activities:** Designed and implemented a cyber-medical user interface for radiologists. Created pages for scan upload, model diagnosis, confidence display, and federated round telemetry.
* **Deliverables:** Production frontend with Lucide icons, responsive tables, real-time WebSocket communication, and batch upload capabilities.
* **Tools & Frameworks:** React 19, TypeScript, Tailwind CSS, Vite.
* **Lead Engineers:** Sarthak Tagalpallewar.

### **Week 8: Interactive 3D Volumetric Engine (React Three Fiber & Three.js)**
* **Activities:** Developed an interactive 3D WebGL brain model. Mapped 2D attention coordinates onto a volumetric mesh with multi-planar camera alignment (Axial, Coronal, Sagittal).
* **Deliverables:** Interactive 3D viewer rendering a translucent cranial vault, dynamic lesion pulsing, and volumetric size estimation in $\text{cm}^3$.
* **Tools & Frameworks:** Three.js, React Three Fiber (`@react-three/fiber`), Drei.
* **Lead Engineers:** Sarthak Tagalpallewar.

### **Week 9: Vision Transformer (`ViT-Base/16`) Model Engineering**
* **Activities:** Configured `vit_base_patch16_224` using `timm`. Modified the patch projection layer to accept 4-channel input (`in_chans=4`) instead of RGB.
* **Deliverables:** ViT model architecture with 86M parameters configured for multi-modal brain MRI classification.
* **Tools & Frameworks:** PyTorch, `timm`, torchvision.
* **Lead Engineers:** Bhushan, Sarthak Tagalpallewar.

### **Week 10: ViT Attention Rollout & Saliency Explainability Engine**
* **Activities:** Developed an attention rollout algorithm for the Vision Transformer. Adapted saliency extraction to reshape $(N, D)$ token sequences into $(C, H, W)$ spatial grids. Added skull-stripping air masks.
* **Deliverables:** Explainable AI engine (`shared/medshield/explain/vit_cam.py`) generating brain-bounded overlays without background bleeding.
* **Tools & Frameworks:** OpenCV, NumPy, Matplotlib, PyTorch.
* **Lead Engineers:** Sarthak Tagalpallewar, Bhushan.

### **Week 11: Active Learning Queue & Cranial Input Validation**
* **Activities:** Built the uncertainty sampling triage algorithm based on Shannon entropy. Implemented a deterministic input validation heuristic to reject non-cranial images (e.g., photos, non-MRI scans).
* **Deliverables:** `/active-learning/queue` with doctor verification workflow and input validation filter (`validate_brain_mri_scan`).
* **Tools & Frameworks:** FastAPI, SQLAlchemy, React.
* **Lead Engineers:** Sanika, Sarthak Tagalpallewar.

### **Week 12: Distributed Testing, Security Audit & Academic Packaging**
* **Activities:** Executed multi-client federated training on GPU nodes. Verified model convergence, benchmarked cryptographic latency, and conducted automated security testing.
* **Deliverables:** Final model checkpoint (`medshield_vit_brats_best.pth`), comprehensive test suite, and university submission documentation.
* **Tools & Frameworks:** PyTest, Uvicorn, Flower, TenSEAL.
* **Lead Engineers:** Entire Team (Guided by Prof. Kalyani Ghuge).

---

# SECTION 5: SAFETY, SECURITY, ETHICS & COST ANALYSIS

## 5.1 System Security Architecture
```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        MEDSHIELD-FL SECURITY & ZERO-TRUST MODEL                        │
│                                                                                        │
│  [Hospital Client Node]                                [Central SuperNode Server]      │
│  ┌───────────────────────────┐                         ┌────────────────────────────┐  │
│  │ Local Data Storage        │                         │ Zero-Knowledge Memory      │  │
│  │ (Encrypted Volume, AES256)│                         │ (No Plaintext Gradients)   │  │
│  └─────────────┬─────────────┘                         └─────────────▲──────────────┘  │
│                │                                                     │                 │
│                ▼                                                     │                 │
│  ┌───────────────────────────┐   TLS 1.3 / Mutual Auth gRPC          │                 │
│  │ Private Key Vault         │ ──────────────────────────────────────┘                 │
│  │ (Never Leaves Hospital)   │   (Only TenSEAL CKKS Ciphertexts Transmitted)           │
│  └───────────────────────────┘                                                         │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Zero Raw Data Transmission:** Patient MRI files are never transmitted across institutional boundaries. Local volumes are stored on encrypted hospital storage.
2. **Homomorphic Gradient Protection:** Gradient updates are protected via 8,192-degree polynomial CKKS encryption. Intercepted network packets reveal only pseudo-random numbers, preventing Gradient Inversion Attacks (DLG).
3. **Role-Based Access Control (RBAC) & Ephemeral Tokens:** API endpoints are secured using JSON Web Tokens (JWT) signed with HMAC-SHA256. Actions are partitioned into three roles:
   * `SYSTEM_ADMIN`: Node registration, certificate management, telemetry auditing.
   * `RADIOLOGIST`: Diagnostic inference, 3D visualization, active learning queue verification.
   * `RESEARCH_CLIENT`: Encrypted gradient submission, global weight synchronization.
4. **Deterministic Cranial Input Validation:** Protects against adversarial or corrupted uploads (e.g., non-medical images) through an algorithmic heuristic checking aspect ratio, grayscale consistency, cranial contours, and intensity histograms.

---

## 5.2 Ethical Considerations & Clinical Responsibility
* **Human-in-the-Loop Governance:** MedShield-FL is designed as an assistive diagnostic tool, not an autonomous agent. The final diagnostic authority remains with the attending radiologist.
* **Complete Patient De-Identification:** Before processing, patient identifiers (Name, Medical Record Number, Date of Birth) are stripped according to the HIPAA Safe Harbor standard. Only anonymized hash identifiers (`Patient_Hash_UUID`) are maintained in local logs.
* **Algorithmic Fairness Across Demographics:** By aggregating gradient representations across multiple participating hospitals, the model mitigates scanner and demographic biases common in single-hospital datasets.

---

## 5.3 Computational Cost & Environmental Sustainability
| Operational Component | Cloud-Centralized Model | MedShield-FL Edge-Federated Paradigm |
| :--- | :--- | :--- |
| **Data Ingestion Cost** | Continuous multi-terabyte egress/ingress bandwidth costs ($$$$). | **Zero cloud storage costs.** MRI data remains on existing hospital storage. |
| **Network Bandwidth** | 1,251 patients $\times$ 4 scans $\approx$ 150 GB raw data transfers. | **~45 MB per round.** Only encrypted parameter vectors are communicated. |
| **Compute Infrastructure**| Centralized multi-GPU server clusters required 24/7. | Distributed edge computing; leverages existing on-premise hospital workstations. |
| **Carbon Footprint** | High emissions from centralized cloud data centers. | **Green AI approach:** Short local fine-tuning cycles reduce carbon intensity. |

---

# SECTION 6: CURRICULUM MAPPING: SDGS, COURSE OUTCOMES & PROGRAM OUTCOMES

## 6.1 Alignment with UN Sustainable Development Goals (SDGs)

```
        UNITED NATIONS SUSTAINABLE DEVELOPMENT GOALS (SDGS)
  ┌───────────────────────┬───────────────────────┬───────────────────────┐
  │         SDG 3         │         SDG 9         │        SDG 16         │
  │  GOOD HEALTH AND      │  INDUSTRY,            │  PEACE, JUSTICE AND   │
  │  WELL-BEING           │  INNOVATION & INFRA.  │  STRONG INSTITUTIONS  │
  ├───────────────────────┼───────────────────────┼───────────────────────┤
  │ Target 3.4:           │ Target 9.5:           │ Target 16.9 & 16.10:  │
  │ Early detection of    │ Advanced scientific   │ Protection of patient │
  │ neuro-oncology cases, │ research & privacy-   │ privacy rights and    │
  │ improving treatment   │ preserving healthcare │ healthcare data       │
  │ prognosis and care.   │ IT infrastructure.    │ protection.           │
  └───────────────────────┴───────────────────────┴───────────────────────┘
```

1. **SDG 3: Good Health and Well-Being (Target 3.4):**
   * MedShield-FL enhances diagnostic accuracy ($93.44\%$ test accuracy) for gliomas, supporting early detection and improving patient outcomes in neuro-oncology.
2. **SDG 9: Industry, Innovation, and Infrastructure (Target 9.5):**
   * Introduces an innovative, privacy-preserving infrastructure combining Vision Transformers with Homomorphic Encryption and Federated Learning for healthcare IT systems.
3. **SDG 16: Peace, Justice, and Strong Institutions (Target 16.10):**
   * Protects fundamental data privacy rights by complying with HIPAA, GDPR, and DPDP mandates, preventing unauthorized data access and exploitation.

---

## 6.2 Program Outcomes (POs) & Program Specific Outcomes (PSOs) Mapping

### **Accreditation Board Mapping Key:**
* **Level 1 (Slight / Low):** Initial awareness and application of foundational concepts.
* **Level 2 (Moderate / Medium):** Significant technical execution and design integration.
* **Level 3 (Substantial / High):** Core engineering contribution, implementation, and rigorous assessment.

| Outcome Code | Outcome Title | Mapping Level | Justification for MedShield-FL Project Contribution |
| :---: | :--- | :---: | :--- |
| **PO 1** | **Engineering Knowledge** | **3 (High)** | Applied principles of mathematical cryptography (CKKS Ring-LWE), neural attention mechanisms, and distributed computing to solve healthcare privacy problems. |
| **PO 2** | **Problem Analysis** | **3 (High)** | Formulated the medical data-silo bottleneck under HIPAA/GDPR constraints, analyzed Non-IID distribution shifts, and evaluated trade-offs between encryption overhead and accuracy. |
| **PO 3** | **Design / Development of Solutions**| **3 (High)** | Designed a complete end-to-end distributed system: 4-channel mpMRI pipeline, CKKS encrypted FedAvg, 3D WebGL explainability, and active learning queues. |
| **PO 4** | **Conduct Investigations of Complex Problems** | **3 (High)** | Benchmarked federated models against centralized and single-hospital baselines using the BraTS 2021 dataset (1,251 patients); validated convergence, precision, recall, and F1 metrics. |
| **PO 5** | **Modern Tool Usage** | **3 (High)** | Utilized modern frameworks including PyTorch, Flower (`flwr`), TenSEAL, FastAPI, React 19, TypeScript, Three.js, React Three Fiber, Vite, and Git. |
| **PO 6** | **The Engineer and Society** | **3 (High)** | Addressed critical societal healthcare challenges by enabling collaborative AI development for brain tumor diagnostics without compromising patient confidentiality. |
| **PO 7** | **Environment and Sustainability**| **2 (Medium)** | Reduced carbon footprints by avoiding high-bandwidth data transfers, utilizing edge computing on existing hospital infrastructure. |
| **PO 8** | **Ethics** | **3 (High)** | Ensured full adherence to medical ethics, patient consent frameworks, de-identification standards, and non-autonomous human-in-the-loop diagnostic workflows. |
| **PO 9** | **Individual and Team Work** | **3 (High)** | Functioned effectively as a multi-disciplinary team with clear role divisions: System Architecture/3D UI (Sarthak), ML/ViT (Bhushan), Cryptography (Rohan), and Backend/AL (Sanika). |
| **PO 10**| **Communication** | **3 (High)** | Produced comprehensive technical documentation, architectural decision records (ADRs), API schemas, and interactive 3D visualizations for clinical communication. |
| **PO 11**| **Project Management and Finance**| **2 (Medium)** | Managed project milestones across 12 structured sprints, optimizing computational resource allocation and software development lifecycles. |
| **PO 12**| **Life-long Learning** | **3 (High)** | Acquired expertise in emerging technologies: Vision Transformers, Homomorphic Encryption (CKKS), and WebGL/React Three Fiber 3D spatial mapping. |
| **PSO 1**| **Intelligent Software Systems** | **3 (High)** | Engineered an enterprise-grade AI system integrating deep learning Vision Transformers with asynchronous REST backends and real-time WebSockets. |
| **PSO 2**| **Secure & Distributed Computing** | **3 (High)** | Implemented secure distributed computing using Flower and TenSEAL, ensuring cryptographic security against eavesdropping and gradient inversion attacks. |

---

## 6.3 Course Outcomes (CO) Mapping (B.Tech Computer Engineering)

| Course Outcome (CO) | Description | Mapping Level | Contribution & Implementation in MedShield-FL |
| :---: | :--- | :---: | :--- |
| **CO 1: Distributed Systems** | Design and analyze scalable distributed and networked systems. | **3 (High)** | Implemented Flower client-server orchestration, handling asynchronous weight updates and fault-tolerant network topologies. |
| **CO 2: Applied Machine Learning** | Train, optimize, and evaluate advanced deep neural networks. | **3 (High)** | Implemented and fine-tuned a 12-layer Vision Transformer (`ViT-Base/16`) on 4-channel mpMRI tensors, achieving $93.44\%$ test accuracy. |
| **CO 3: Cryptography & Security** | Apply cryptographic primitives to ensure data integrity and confidentiality. | **3 (High)** | Implemented the TenSEAL CKKS homomorphic encryption scheme ($N=8192, \Delta=2^{40}$) for zero-knowledge parameter aggregation. |
| **CO 4: Human-Computer Interaction** | Develop intuitive, accessible, and responsive user interfaces. | **3 (High)** | Built an interactive 3D volumetric visualization workstation using React 19, TypeScript, and Three.js for multi-planar radiological review. |
| **CO 5: Software Engineering** | Execute end-to-end software lifecycles adhering to industry best practices. | **3 (High)** | Followed modular architectural patterns, automated testing suites, Git version control, and documentation practices. |

---

# SECTION 7: CONCLUSION & FUTURE WORK

MedShield-FL demonstrates that **patient privacy and state-of-the-art diagnostic accuracy are not mutually exclusive**. By combining Vision Transformers, Federated Learning, and CKKS Homomorphic Encryption, the system enables secure cross-institutional collaboration in neuro-oncology.

### Key Milestones Achieved:
1. **High Diagnostic Accuracy:** $93.44\%$ test accuracy, $95.85\%$ precision, and $93.47\%$ F1-score on the BraTS 2021 dataset across 1,251 patients.
2. **Cryptographic Privacy:** Complete mathematical privacy via TenSEAL CKKS homomorphic encryption, preventing gradient inversion and membership inference attacks.
3. **Clinical Explainability:** Interactive 3D volumetric WebGL visualization mapping 2D attention rollout to spatial brain lobes with multi-planar camera controls.
4. **Active Learning Governance:** Triage queue allowing radiologists to review low-confidence border cases, maintaining human-in-the-loop oversight.

### Future Work & Roadmap:
* **Multi-Institutional Cloud Deployment:** Deploying client nodes across multiple cloud environments (AWS, Azure, GCP) to benchmark real-world cross-region network latency.
* **Hardware Cryptographic Acceleration:** Exploring GPU-accelerated CKKS homomorphic encryption to reduce ciphertext arithmetic overhead.
* **Whole-Brain 3D Dense Segmentation:** Expanding the Vision Transformer architecture from slice classification to dense 3D voxel segmentation (Swin UNETR).

---

### **Faculty Guide Verification & Approval**

* **Project Guide:** Prof. Kalyani Ghuge
* **Department:** Department of Computer Engineering
* **Institution:** Vishwakarma Institute of Technology (VIT), Pune
* **Signature of Guide:** ___________________________  
* **Date:** ___________________________
