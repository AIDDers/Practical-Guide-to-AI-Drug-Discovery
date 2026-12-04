<div align="center">

<img src="assets/book-cover.jpg" alt="의료 바이오 연구자를 위한 AI 신약개발 실전 가이드 표지" width="270">

# 의료 바이오 연구자를 위한 AI 신약개발 실전 가이드

**실습 코드 · AI-Aided Drug Discovery Notebooks**

[![노트북 13개](https://img.shields.io/badge/노트북-13개-2ea44f)](https://github.com/AIDDers/Practical-Guide-to-AI-Drug-Discovery)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![Google Colab](https://img.shields.io/badge/실행-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com)

**[교보문고에서 구매](https://product.kyobobook.co.kr/detail/S000221263887)** · **[메디컬플러스에서 구매](https://www.medicalplus.co.kr/book/book_view.asp?G_CODE=2089000000216)**

</div>

본 저장소는 *의료 바이오 연구자를 위한 AI 신약개발 실전 가이드* 교재의 실습 코드를 담은 공식 리포지토리입니다. 파이썬·통계 기초부터 분자·단백질 데이터 처리, QSAR / ChemBERTa / GNN 모델링, 그리고 타겟발굴부터 가상 스크리닝까지 이어지는 신약개발 전 과정의 실습을 13개의 Jupyter 노트북으로 제공합니다.

> *This repository hosts the companion Jupyter notebooks for the Korean-language textbook "AI Drug Discovery: A Practical Guide for Medical & Bio Researchers" (AIDD). The 13 notebooks walk through the full pipeline — from Python and statistics foundations, through molecular / protein data handling and modern ML (QSAR, ChemBERTa, GNNs), to an end-to-end drug-discovery workflow (target discovery → compound evaluation → docking → virtual screening → optimization).*

---

## 소개 / Introduction

본 교재는 **신약개발에 AI/ML을 적용하고자 하는 의료·바이오 분야 연구자, 학생, ML 엔지니어, 그리고 computational chemist**를 대상으로 합니다. 책과 코드를 함께 학습하면 다음을 직접 구현할 수 있게 됩니다.

- ChEMBL 데이터를 활용한 **QSAR 모델링** (Random Forest, XGBoost, TabPFN 등)
- 화학 언어 모델 **ChemBERTa의 파인튜닝**
- **그래프 신경망(GCN, GIN, D-MPNN)** 기반 분자 물성 예측
- **AutoDock Vina / AutoDock-GPU**를 활용한 분자 도킹 및 대규모 가상 스크리닝
- 문헌 마이닝과 LLM을 결합한 **타겟 발굴 워크플로우**

> *Audience: medical/bio researchers, students, ML engineers, and computational chemists interested in applying AI to drug discovery. After working through the notebooks you'll be able to build QSAR models on ChEMBL data, fine-tune ChemBERTa, train GNNs, run AutoDock-based docking & virtual screening, and combine literature mining with LLMs for target discovery.*

## 목차 / Table of Contents

### 2장. 기초 다지기 / Foundations
파이썬과 통계 분석의 기본기를 다져 이후 장의 ML/DL 실습을 준비합니다.

| 노트북 / Notebook | 내용 요약 / Summary | 주요 도구 / Key Libraries |
|---|---|---|
| **2.1 Python 기초 다지기** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gi9kDpE7H3CpLA69rhMsY6k2AYL2WfDo) | 자료형, 자료구조, 제어문, 함수, 클래스, pandas 데이터 처리 및 시각화 기초 / Python data types, collections, control flow, OOP, pandas and matplotlib basics | pandas, numpy, matplotlib, seaborn |
| **2.3 통계 기초 다지기** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1-J9M3m3DAwugtf8I37B3VgObKlqbf2oO) | 기술통계, 정규성 검정, 가설검정(t-test, ANOVA), 회귀 진단, 분류 모델 평가 / Descriptive stats, normality and hypothesis tests, regression diagnostics, classification metrics | scipy, statsmodels, scikit-learn |

### 3장. 분자·단백질·데이터 다루기 / Working with Molecular Data
신약개발에서 다루는 핵심 데이터 — 분자(SMILES), 단백질(PDB), 그리고 데이터셋 — 의 표현과 전처리를 학습합니다.

| 노트북 / Notebook | 내용 요약 / Summary | 주요 도구 / Key Libraries |
|---|---|---|
| **3.1 분자다루기** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1i1mdX8oxi2DLe4oLMSPRGUpRMc1ZB5OL) | SMILES 파싱, RDKit 분자 디스크립터(217+), 핑거프린트(ECFP4, MACCS), 부분구조 검색, QED/SA Score / SMILES handling, RDKit descriptors and fingerprints, substructure search, drug-likeness metrics | RDKit, PubChemPy, NetworkX |
| **3.2 단백질다루기** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12LVN3TwustCffobDuVwqfRg7Qdku4drO) | PDB 구조 파싱, 서열 원-핫 인코딩, 접촉 맵(contact map), 3D voxel 그리드, py3Dmol 시각화 / PDB parsing, residue graphs, 3D voxel grids, structure visualization | Biopython, py3Dmol |
| **3.3 데이터다루기** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Mg7ILEwzSjxJPSkLMueVXza6bYLw7FLC) | ChEMBL 등 공개 데이터베이스에서 분자 데이터 수집·정제·전처리 / Collecting, cleaning, and preprocessing molecular datasets from public DBs | ChEMBL API, RDKit, pandas |

### 4장. 머신러닝과 딥러닝 / ML & DL for Chemistry
고전 ML부터 트랜스포머·GNN까지, 분자 물성/활성 예측의 핵심 모델링 기법을 다룹니다.

| 노트북 / Notebook | 내용 요약 / Summary | 주요 도구 / Key Libraries |
|---|---|---|
| **4.1 머신러닝 기반 QSAR모델링** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/15NAk1hrkKmb0-xOws5NpIGaZQwAVkVYw?usp=sharing) | ChEMBL JAK2 데이터로 회귀·분류 모델 비교: Linear/Ridge/SVR/RF/XGBoost/TabPFN / Compare regression & classification models on ChEMBL JAK2 pIC50 prediction | scikit-learn, XGBoost, TabPFN, RDKit |
| **4.2 ChemBERTa: 화학을 위한 언어 모델** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1iSMIaqa_Y2I9VX3kR7s-z88ob_KuHzJ6?usp=sharing) | 사전학습된 ChemBERTa-77M을 SMILES 회귀 태스크로 파인튜닝 / Fine-tune pre-trained ChemBERTa on a SMILES regression task | Hugging Face Transformers, PyTorch Lightning |
| **4.3 그래프 신경망 (Graph Neural Networks)** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1GLMef2g7Fj9mPNsQqMGTp2GSsIPS25gJ) | QM9에서 GCN·GIN 학습, ChemProp(D-MPNN) CLI 활용 / Train GCN/GIN on QM9, use ChemProp's D-MPNN pipeline | PyTorch Geometric, ChemProp, RDKit |

### 5장. 신약개발 워크플로우 / Drug Discovery Workflow
앞 장의 도구를 엮어 **타겟 발굴 → 화합물 평가 → 결합 예측 → 가상 스크리닝 → 최적화**의 실제 신약개발 파이프라인을 단일 케이스 스터디(페니실린 내성)로 따라갑니다.

| 노트북 / Notebook | 내용 요약 / Summary | 주요 도구 / Key Libraries |
|---|---|---|
| **5.1 타겟발굴** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1YBX1XrSQ853MLMItCLvElk-iUQy-vtjv) | PubMed 문헌 마이닝 + LLM(Gemini)으로 페니실린 내성 타겟 식별 및 가중치 순위 / PubMed mining combined with an LLM to extract and rank drug targets | Biopython (Entrez), Google GenAI |
| **5.2 초기 화합물 평가** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1szl3b9b0qu7yF5_HFg4tcnf9uHKn8wEU) | Lipinski 규칙, QED, SA Score, PAINS 필터 등 약물성 평가 / Drug-likeness, synthetic accessibility, and PAINS filtering | RDKit, SA_Score |
| **5.3 타겟결합예측** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1vvg4HEusdauMCl-RH3lRXLZ8EHKlUaFQ) | AutoDock Vina로 도킹: 리간드 3D 생성, PDBQT 변환, redocking 및 apo/holo 비교 검증 / Molecular docking with AutoDock Vina, including redocking validation | AutoDock Vina, OpenBabel, RDKit, py3Dmol |
| **5.4 대규모 탐색** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1CEN5Hex5Pl4aiAyxAKerM57VTPOp4lq3) | β-락탐 1,000개 화합물의 GPU 도킹, 두 타겟(6BSR/1IYS) 선택성 분석 / GPU-accelerated virtual screening of 1,000 compounds across two targets for selectivity | AutoDock-GPU, AutoGrid, RDKit, pandas |
| **5.5 후보물질 최적화** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Mv4q20_0QuX0mchuim05hBGx_kzqwbfv) | 선정된 히트 화합물의 구조 기반 최적화 / Structure-based optimization of selected hit compounds | RDKit |

---

## 사용 도구 / Tools & Libraries

전체 노트북에서 사용하는 주요 라이브러리입니다. 각 노트북 상단의 import 셀에서 정확한 설치 명령을 확인할 수 있습니다.

- **Chemistry**: RDKit, OpenBabel, PubChemPy, ChemBERTa, ChemProp
- **Biology**: Biopython, py3Dmol
- **Machine Learning / Deep Learning**: scikit-learn, XGBoost, TabPFN, PyTorch, PyTorch Geometric, Hugging Face Transformers, PyTorch Lightning
- **Docking**: AutoDock Vina, AutoGrid, AutoDock-GPU *(5.3, 5.4 노트북 전용 / used only in Ch. 5.3 and 5.4)*
- **Data & Stats**: pandas, numpy, scipy, statsmodels, matplotlib, seaborn

---

## 데이터셋 / Datasets

| 데이터셋 / Dataset | 사용 노트북 / Used in | 설명 / Description |
|---|---|---|
| ChEMBL (JAK2 IC50) | 3.3, 4.1, 4.2 | JAK2 키나아제 IC50 약 14,000건 / ~14k IC50 records for JAK2 kinase |
| QM9 | 4.3 | 13만 분자의 양자역학적 물성 데이터 / 130k molecules with QM properties |
| PDB 구조 / PDB Structures | 3.2, 5.1, 5.3, 5.4 | 6BSR, 1IYQ, 1IYS, 6BSQ (PBP / β-lactamase) |
| PubMed 초록 / PubMed abstracts | 5.1 | 페니실린 내성 관련 논문 77편 / 77 papers on penicillin resistance |
| β-락탐 화합물 라이브러리 / β-lactam library | 5.4 | 가상 스크리닝용 1,000개 화합물 (전체 613k에서 추출) / 1,000-compound subset from a 613k β-lactam library |

---

## 시작하기 / Getting Started

대부분의 노트북은 **Google Colab**에서 가장 쉽게 실행할 수 있습니다. RDKit, PyTorch, Hugging Face Transformers 등 무거운 의존성이 사전 설치되어 있고, 4장과 5장은 GPU 가속을 활용하기 때문입니다.

- **추천 환경 / Recommended**: Google Colab (GPU 런타임)
- **로컬 실행 / Local**: Python 3.10+, 각 노트북의 첫 셀에 있는 `pip install` 명령을 따라 설치
- **주의 / Note**: `5.3 타겟결합예측`과 `5.4 대규모 탐색`은 AutoDock Vina / AutoDock-GPU 바이너리와 GPU가 필요합니다. Colab GPU 런타임 사용을 강력히 권장합니다.

> *Most notebooks run easiest on Google Colab. Notebooks 5.3 and 5.4 specifically require AutoDock binaries and a GPU — a Colab GPU runtime is strongly recommended for those.*

---

## 학습 경로 / Learning Path

노트북은 **2장 → 3장 → 4장 → 5장**의 순서로 학습하도록 설계되어 있습니다. 5장의 워크플로우 노트북들은 3장(분자/단백질 데이터 처리)과 4장(QSAR/ChemBERTa/GNN)에서 다룬 기법을 페니실린 내성이라는 하나의 케이스 스터디 위에서 연결합니다.

> *Follow the notebooks linearly (Ch. 2 → 5). The Ch. 5 workflow notebooks weave the molecular / protein handling from Ch. 3 and the modeling techniques from Ch. 4 into a single penicillin-resistance case study.*

---

## 저자 / Authors

**강성준 · 김도균 · 한진선** 공저 — 범문에듀케이션

문의나 오류 제보는 [Issues](https://github.com/AIDDers/Practical-Guide-to-AI-Drug-Discovery/issues)에 남겨 주세요.
