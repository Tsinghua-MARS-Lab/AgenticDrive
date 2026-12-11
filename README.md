<div align="center">

# AgenticDrive

### *Agent-Guided Ensemble Planning: nuReasoning Challenge 2026 1st Place Solution*

**NeurIPS 2026 Workshop on World Models in Physical AI — Champion (1st Place Overall, Planning & Reasoning)**

[Weicheng Zheng](https://wczheng.github.io/)<sup>1,2,*</sup>, Qiao Sun<sup>2,*</sup>, Bin Zhang<sup>2</sup>, Baoyun Wang<sup>3</sup>, Wenbo Wang<sup>4</sup>, Fei Su<sup>4</sup>, Yin Zhou<sup>4</sup>, [Hang Zhao](https://hangzhaomit.github.io/)<sup>1,2,&dagger;</sup>

**Team MARS Lab**

<sup>1</sup>IIIS, Tsinghua University &nbsp;&middot;&nbsp; <sup>2</sup>Shanghai Qi Zhi Institute &nbsp;&middot;&nbsp; <sup>3</sup>Tongji University &nbsp;&middot;&nbsp; <sup>4</sup>Guangzhou Automobile Group Co., Ltd.

<sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author (`hangzhao@mail.tsinghua.edu.cn`)

<p align="center">
  <a href="docs/Agent-Guided_Ensemble_Planning_nuReasoning_2026.pdf">
    <img src="https://img.shields.io/badge/Technical_Report-PDF-b31b1b?style=flat-square&logo=adobeacrobatreader&logoColor=white" alt="Technical Report PDF">
  </a>
  <a href="https://drive.google.com/file/d/1WV7RhQbHYBO7Nkla487a6PE6jrWBYTUP/view">
    <img src="https://img.shields.io/badge/Presentation_%26_Demo-Video_(8:32)-d4a562?style=flat-square&logo=googledrive&logoColor=white" alt="Presentation & Demo Video">
  </a>
  <a href="https://huggingface.co/spaces/nureasoning/nureasoning-challenge-2026">
    <img src="https://img.shields.io/badge/nuReasoning_2026-1st_Place_(0.8312)-1e293b?style=flat-square&logo=huggingface&logoColor=white" alt="nuReasoning Challenge 2026">
  </a>
  <a href="assets/certificate_champion.jpg">
    <img src="https://img.shields.io/badge/Certificate-Champion-c27803?style=flat-square" alt="Champion Certificate">
  </a>
</p>

</div>

---

**AgenticDrive** is Tsinghua MARS Lab's repository for agentic autonomous driving. We start by releasing the **technical report** and **presentation demo** for **Agent-Guided Ensemble Planning**, our **1st-place solution** to the [nuReasoning Challenge 2026](https://huggingface.co/spaces/nureasoning/nureasoning-challenge-2026) (NeurIPS 2026 Workshop on World Models in Physical AI), followed by the full **AgenticDrive** paper and open-source codebase.

## Presentation & Demo

Click the thumbnail below to watch the full **8:32 presentation & demo video** (1080p, narrated walkthrough of sample averaging, diverse VLA ensembling, and agentic mode selection):

<div align="center">
  <a href="https://drive.google.com/file/d/1WV7RhQbHYBO7Nkla487a6PE6jrWBYTUP/view">
    <img src="assets/video_poster.jpg" alt="Watch Agent-Guided Ensemble Planning Presentation & Demo (8:32)" width="88%">
  </a>
  <br>
  <sub><a href="https://drive.google.com/file/d/1WV7RhQbHYBO7Nkla487a6PE6jrWBYTUP/view">▶ Watch Full Presentation & Demo Video on Google Drive (1080p, 8:32)</a> &nbsp;|&nbsp; <a href="docs/Agent-Guided_Ensemble_Planning_nuReasoning_2026.pdf">📄 Read the Technical Report (PDF)</a></sub>
</div>

## News & Release Plan

- **`2026-12-11`** — Released the technical report ([PDF](docs/Agent-Guided_Ensemble_Planning_nuReasoning_2026.pdf)), narrated presentation & demo ([Video](https://drive.google.com/file/d/1WV7RhQbHYBO7Nkla487a6PE6jrWBYTUP/view)), and [Champion Certificate](assets/certificate_champion.jpg).
- **`2026-12`** — **Team MARS Lab** won **1st Place** overall (**0.8312**), 1st in Planning (**0.8292**), and 1st in Scene Reasoning (**0.8373**) at the **nuReasoning Challenge 2026** (NeurIPS 2026 Workshop).

**Roadmap:**
- [x] Technical Report — *Agent-Guided Ensemble Planning: nuReasoning Challenge 2026 1st Place Solution* ([PDF](docs/Agent-Guided_Ensemble_Planning_nuReasoning_2026.pdf))
- [x] Presentation & Demo Video ([Google Drive](https://drive.google.com/file/d/1WV7RhQbHYBO7Nkla487a6PE6jrWBYTUP/view))
- [ ] Full **AgenticDrive** Paper
- [ ] Open-Source Codebase & Checkpoints

## Method Overview: *VLAs Write, the Agent Chooses*

<div align="center">
  <img src="assets/figure1_overview.png" alt="Overview of Agent-Guided Ensemble Planning" width="100%">
</div>

Autonomous driving is inherently multimodal, yet a vehicle can only execute one plan. Our solution separates trajectory extraction into two complementary problems — **average within a mode, and choose across modes**:

1. **Sample Averaging Removes Greedy Bias** — Built on the 10B vision-language backbone of Alpamayo 1.5 with DriveMA's verifiable meta-action format, averaging 64 stochastic samples yields the minimum-Bayes-risk plan under squared error, lifting test NPS from `0.7845` (greedy) to `0.8014`.
2. **Diverse Five-Model VLA Ensemble** — Pooling `5 × 64 = 320` plans across five models diversified by training recipe and lineage (`Joint`, `AD-Pretrain`, `Object` LoRA, `RL` via GRPO with leave-one-out mean reward, and `WOD-init`) cancels correlated errors and raises test NPS to `0.8228`.
3. **Agentic Mode Selection on High-Divergence Clips** — When samples split across incompatible maneuvers (e.g., turning left vs. right around a closed lane), the ensemble mean steers into the gap between modes. A label-free geometric divergence score $\delta = \min_k \frac{1}{5}\sum_t \|s_{k,t} - \bar{p}_t\|$ flags the most divergent clips and hands candidate modes to a tool-using coding agent, which inspects all 8 cameras across past frames via Python visualization tools to select the right maneuver — raising test NPS to **`0.8292`**.
4. **Scaled Scene Reasoning (VQA)** — Expanding weak question categories across **1,024,611 QA pairs** (43 types, 9,888 clips) from the WOD-E2E checkpoint lifts test scene reasoning from `0.7007` to **`0.8373`**.

## Challenge Results

### nuReasoning Challenge 2026 Leaderboard

| Rank | Team | Final | Planning (75%) | Reasoning (25%) |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **MARS Lab (ours)** | **0.8312** | **0.8292** | **0.8373** |
| 2 | HKUST VIL &times; DeepRoute.ai | 0.8302 | 0.8286 | 0.8350 |
| 3 | ZSD | 0.8258 | 0.8227 | 0.8350 |
| 4 | SimForge | 0.8233 | 0.8224 | 0.8260 |
| 5 | SSAD Collab | 0.7691 | 0.7953 | 0.6903 |
| 6 | NYCU_CSSP917_Lab | 0.7444 | 0.7455 | 0.7410 |
| — | Baseline (nuVLA + Qwen3.5-4B SFT) | 0.6952 | 0.7294 | 0.5923 |

### Test Planning Progression by Component

| Planner | Test NPS |
| :--- | :---: |
| Joint, greedy decoding | 0.7845 |
| Joint, mean of 64 samples | 0.8014 |
| + AD-Pretrain; + RL | 0.8164; 0.8175 |
| + Object, + WOD-init (with validation fine-tuning) | 0.8199 |
| Object at double weight | 0.8228 |
| + Agentic mode selection on top 120 clips | 0.8259 |
| **+ Agentic mode selection on top 480 clips** | **0.8292** |

### Qualitative Examples

<div align="center">
  <img src="assets/figure3_examples.png" alt="Qualitative examples of agentic mode selection" width="100%">
  <br>
  <sub>Agentic selection vs. ensemble mean (blue), agent's choice (orange), and human trajectory (green) with per-clip NPS (mean &rarr; choice).</sub>
</div>

<br>

<details>
<summary><strong>🏆 Champion Certificate — First Place, nuReasoning Challenge 2026 (NeurIPS 2026)</strong></summary>
<br>
<div align="center">
  <img src="assets/certificate_champion.jpg" alt="Certificate of Achievement — Champion (First Place), nuReasoning Challenge 2026" width="75%">
</div>
</details>

## Citation

If you find our technical report or solution useful, please consider citing:

```bibtex
@inproceedings{zheng2026agentguided,
  title     = {Agent-Guided Ensemble Planning: nuReasoning Challenge 2026 1st Place Solution},
  author    = {Zheng, Weicheng and Sun, Qiao and Zhang, Bin and Wang, Baoyun and Wang, Wenbo and Su, Fei and Zhou, Yin and Zhao, Hang},
  booktitle = {NeurIPS 2026 Workshop on World Models in Physical AI (nuReasoning Challenge 2026)},
  year      = {2026}
}
```

## Related Works from Tsinghua MARS Lab

- **[DriveMA](https://github.com/Tsinghua-MARS-Lab/DriveMA)** — *Driving Vision-Language-Action Models with Verifiable Meta-Actions* (CoRL 2026)
- **[DriveAgent-R1](https://github.com/Zwc2003/DriveAgent-R1)** — *Advancing VLM-based Autonomous Driving with Active Perception and Hybrid Thinking* (ICLR 2026)
