# IDM-BoT-SORT | Identity-Managed BoT-SORT for Individual Fish Tracking with VIE Tags in Aquaculture Tanks

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-GPL--2.0-green)
![Task](https://img.shields.io/badge/Task-Individual%20Fish%20Tracking-orange)

---

## 📖 Preface

Long-term monitoring of individual fish in clear-water recirculating aquaculture systems (RAS) provides a data foundation for **growth analysis, early disease warning, welfare assessment, and refined farm management**. However, the visual similarity among fish of the same species, mutual occlusion, and abrupt pose changes make it difficult to maintain a consistent identity for each individual over long recordings.

In this work, **visible implant elastomer (VIE) tags** are used to assist manual identification and annotation, and a vision-based pipeline is developed to track **known individuals** in a **closed-world** setting:

| Stage | Method |
| :--- | :--- |
| Object detection | **YOLO11n** |
| Fish re-identification (Re-ID) | **DenseNet121** |
| Multi-object tracking (MOT) | **BoT-SORT** |
| Identity management (this work) | **IDM-BoT-SORT** |

**IDM-BoT-SORT** extends BoT-SORT with three identity-management mechanisms:

1. **Voting-based smoothing** — suppresses identity flicker caused by single-frame misclassification;
2. **Permanent-slot takeover** — prevents the identity slots of known individuals from being taken over by new targets;
3. **Matching-consistency constraint** — enforces consistency between detections and identities during association.

### Challenges

- **Extremely similar appearance**: fish of the same species share nearly identical body shape, texture, and coloration, which limits the discriminative power of Re-ID features;
- **Severe occlusion**: bubble occlusion and close interactions between individuals cause frequent target loss;
- **Abrupt pose changes**: flexible body deformation and sudden turns destabilize both the motion and appearance models.

### Datasets

Two self-built datasets comprising **18 fish** in total:

- **Crucian carp**: 9 individuals, fast-swimming;
- **Largemouth bass**: 9 individuals, with more severe bubble occlusion and close interactions.

Videos were captured with an overhead camera above the tank (**above-water view**), and VIE tags were used to confirm individual identity during manual annotation.

### Main Results

| Model | HOTA/% | MOTA/% | MOTP/% | IDF1/% | IDAcc/% | IDSW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| IDM-BoT-SORT (Crucian carp) | **77.75** | 97.43 | 82.26 | **94.40** | **94.84** | 69 |
| IDM-BoT-SORT (Largemouth bass) | 77.05 | 96.08 | 85.14 | 88.75 | 89.21 | 109 |

The results show that the method maintains consistent individual identities under both sets of challenges; identity accuracy (IDF1 / IDAcc) is somewhat lower on the largemouth bass recordings, where bubble occlusion and close interactions are more severe.

---

## 🎬 Demo Videos

| Video | Species | Description |
| :--- | :--- | :--- |
| [▶ Crucian_carp_video1.mp4](video/Crucian_carp_video1.mp4) | Crucian carp | Tracking demo |
| [▶ Crucian_carp_video2.mp4](video/Crucian_carp_video2.mp4) | Crucian carp | Tracking demo |
| [▶ Largemouth_mass_video3.mp4](video/Largemouth_mass_video3.mp4) | Largemouth bass | Tracking demo |
| [▶ Largemouth_mass_video4.mp4](video/Largemouth_mass_video4.mp4) | Largemouth bass | Tracking demo |

---

## 📄 License

This project is released under the [GPL-2.0](LICENSE) license.
