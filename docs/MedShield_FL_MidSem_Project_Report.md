# MEDSHIELD-FL: PRIVACY-PRESERVING FEDERATED LEARNING FRAMEWORK FOR CLINICAL BRAIN TUMOR DETECTION

**Project Type:** Major Academic Project / Final Year Evaluation
**Milestone:** Mid-Semester Evaluation & Progress Report
**Date:** September 2026
**System Status:** Full Architecture, Pipeline & UI Complete; Global Model in Active Convergence

---

## 1. Executive Summary

Modern deep learning achieves state-of-the-art diagnostic accuracy in neuro-oncology, yet healthcare deployment is constrained by stringent data protection regulations (**HIPAA**, **GDPR**, and the **Digital Personal Data Protection Act**). Hospitals cannot aggregate sensitive patient MRI scans into centralized repositories. Furthermore, individual hospitals suffer from the **"small-data weakness"**—isolated on-premise models trained on limited, non-IID patient demographics fail to generalize to cross-institutional scanner distributions.

**MedShield-FL** solves this fundamental bottleneck through a decentralized, privacy-first paradigm: **moving the model to the data rather than data to the model**. By combining **Federated Learning (Flower framework)** with **CKKS Homomorphic Encryption (TenSEAL)** and **Vision Transformers (ViT)**, medical institutions collaboratively train a unified global diagnostic model while guaranteeing that patient MRI scans and plaintext model gradients never leave the hospital’s secure firewall.

---

## 2. System Architecture & High-Level Design

MedShield-FL is architected across four decoupled layers ensuring physical and cryptographic separation between hospital clients and the aggregation server:

```
┌────────────────────────────────────────────────────────────────────────┐
│                   HOSPITAL 1 (e.g., Pune City Hospital)               │
│  [Local BraTS mpMRI Scans] ──► [ViT Local Training] ──► [CKKS Encrypt] │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ (Ciphertext Gradients Only)
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   CENTRAL FEDERATED AGGREGATOR (SuperNode)             │
│  • Encrypted FedAvg Strategy (Averages ciphertexts without decryption) │
│  • Global Model Synchronization & Audit Trail Logging                  │
└────────────────────────────────────┬───────────────────────────────────┘
                                     ▲
                                     │ (Ciphertext Gradients Only)
┌────────────────────────────────────┴───────────────────────────────────┐
│                   HOSPITAL 2 (e.g., VIT Medical Center)               │
│  [Local BraTS mpMRI Scans] ──► [ViT Local Training] ──► [CKKS Encrypt] │
└────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   CLINICAL INTELLIGENCE & WORKSTATION                 │
│  • Real-Time WebSocket Telemetry Stream                                │
│  • 2D ViT Grad-CAM Attention Heatmaps (Brain-Masked Saliency)          │
│  • Interactive 3D Multi-Planar Volumetric Reconstruction               │
│  • Doctor Diagnostic Review & Verification Queue                       │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Progress & Completed Modules Till Date

The foundational engineering, distributed infrastructure, and clinical workstations have been fully realized:

### ✅ Module 1: Multi-Modal Data Engineering Pipeline
* **Multi-Format Processing:** Engineered loaders supporting raw 3D NIfTI (`.nii`, `.nii.gz`), preprocessed multi-channel tensors (`.npy`), and clinical 2D image formats (`.png`, `.jpg`).
* **BraTS 2021 mpMRI Standard:** Full support for the four core neuro-radiological sequences:
  * **T1-weighted (T1):** Anatomical structure and gray/white matter boundaries.
  * **T1-contrast enhanced (T1ce):** Active neoplastic vascularization and enhancing tumor rims.
  * **T2-weighted (T2):** Vasogenic edema and fluid accumulation.
  * **T2 Fluid-Attenuated Inversion Recovery (FLAIR):** Peritumoral hyperintensity with CSF attenuation.
* **Patient-Stratified Splitting:** Rigorous patient-level partitioning preventing slice leakage across training, validation, and testing cohorts.

### ✅ Module 2: Homomorphic Encryption & Secure Aggregation
* **TenSEAL CKKS Implementation:** Deployed the Cheon-Kim-Kim-Song (CKKS) encryption scheme over fixed-point real-number vectors.
* **Zero-Knowledge Aggregator:** The central SuperNode executes tensor addition and scalar multiplication directly on encrypted ciphertexts. Secret keys remain strictly confined to local hospital nodes.
* **Selective Weight Encryption:** To overcome computational overhead, cryptographic budgets are optimized by encrypting the classification head and key projection layers while tracking parameter drift.

### ✅ Module 3: Explainable AI (ViT Grad-CAM Engine)
* **Attention Extraction:** Saliency engine adapted for Vision Transformer token sequences (reshaping $(N, D)$ embeddings into $(C, H, W)$ feature representations).
* **Radiological Brain-Masking:** Algorithmic skull-stripping air-mask eliminates background noise and prevents color bleeding outside the cranial boundary.
* **Lesion Localization:** Automated calculation of peak attention coordinates $(X, Y)$ and clinical classification of anatomical lobes (Frontal, Temporal, Parietal, Occipital).

### ✅ Module 4: Interactive 3D Volumetric Reconstruction
* **Multi-Planar Viewing:** Interactive Three.js/WebGL canvas featuring radiological view planes:
  * **Axial (Top-Down / Z-axis)**
  * **Coronal (Frontal / Y-axis)**
  * **Sagittal (Lateral Profile / X-axis)**
  * **Isometric 3D Orbit**
* **Deterministic Spatial Localization:** Translates 2D attention coordinates into 3D volumetric coordinates $(X, Y, Z)$ inside a procedural anatomical brain model.
* **Clean Scan Verification:** Differentiates healthy scans (clear cranial vault with teal/emerald aura) from malignant scans (pulsing lesion mass with estimated volumetric metric in $\text{cm}^3$).

### ✅ Module 5: Clinical Workstation & Real-Time Monitoring
* **FastAPI Asynchronous Backend:** High-throughput REST API with SQLite/PostgreSQL persistence, JWT authentication, and structured database models.
* **Live WebSocket Telemetry:** Live streaming of encrypted hospital round aggregation (`/ws/fl-stream`), displaying real-time cryptographic handshakes and gradient aggregation.
* **Doctor Review Queue:** Verification interface allowing attending radiologists to accept, re-evaluate, or reject AI-generated diagnoses before formal EHR commitment.

---

## 4. Current Status of Model Training & Target Milestones

> [!NOTE]
> ### Status of Global Diagnostic Model Training
> The underlying deep neural network—a **Vision Transformer (`vit_base_patch16_224`)**—is currently undergoing continuous distributed federated training across our simulated institutional clients.
>
> Because Federated Learning with Homomorphic Encryption incurs unique mathematical constraints (gradient quantization, ciphertext scaling, and Non-IID client drift), hyperparameter tuning (learning rate warm-up, weight decay calibration, and client epoch scheduling) is actively in progress.
>
> **Current Developmental Status:**
> * Intermediate checkpoints are actively learning spatial tumor feature representations across local hospital client partitions.
> * As local training rounds and encrypted gradient aggregations continue, the global model is moving towards its convergence trajectory.
> * **Deployment Milestone:** As soon as the global model reaches and stabilizes above our benchmark clinical reliability threshold (**$\ge 85\%$ accuracy** across multi-institutional validation sets), the finalized checkpoint weights will be formally frozen and mounted onto the live production backend.
>
> **For the current mid-semester demonstration, all system architecture components, encrypted federated pipelines, Grad-CAM visualization, and 3D reconstruction workstations are 100% operational and verifiable.**

---

## 5. Technology Stack Summary

| Domain | Frameworks & Tools | Purpose |
| :--- | :--- | :--- |
| **Frontend UI** | React 19, TypeScript, Tailwind CSS, Lucide Icons | Responsive Cyber-Medical Radiologist Workstation |
| **3D Graphics** | Three.js, React Three Fiber (`@react-three/fiber`), Drei | Real-time multi-planar 3D volumetric exploration |
| **Backend API** | FastAPI, Uvicorn, SQLAlchemy, Pydantic | Secure RESTful endpoints, auth, and async pipelines |
| **Federated Engine**| Flower (`flwr`), NumPyClient, FedAvg Strategy | Multi-client distributed node orchestration |
| **Privacy / Crypto**| TenSEAL (Microsoft SEAL wrapper), CKKS Scheme | Fully Homomorphic Encryption of gradient tensors |
| **Deep Learning** | PyTorch, `timm` (Vision Transformer ViT-Base/16) | Medical image feature extraction and classification |
| **Medical Imaging** | NiBabel, OpenCV, NumPy, Matplotlib | NIfTI mpMRI reading, skull-stripping, and Grad-CAM |

---

## 6. Next Steps Towards Final Submission

1. **Model Convergence & Checkpoint Locking:** Complete the distributed hyperparameter sweep to achieve the $\ge 85\%$ validation accuracy target and lock the final global weights.
2. **Active Learning Smart-Assistant:** Finalize entropy-based uncertainty sampling to automatically flag low-confidence border cases into the Senior Radiologist Review Queue.
3. **End-to-End Stress & Latency Benchmarking:** Benchmark ciphertext transmission sizes and decryption latency under simulated bandwidth constraints across multi-hospital network topologies.
4. **Final Packaging & Deployment:** Containerize all four sub-systems (Frontend, FastAPI Backend, Flower Server, and Client Workers) using `docker-compose` for streamlined multi-node cloud evaluation.
