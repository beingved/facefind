# FaceFind benchmarks

Gallery: LFW, 11,442 faces of 5,749 people (up to 20 photos each).
Pipeline: MediaPipe BlazeFace detection, FaceNet (InceptionResnetV1, VGGFace2) 512-d embeddings, cosine similarity.
0 photos had no detected face and were skipped.

## Retrieval (leave-one-out over 7,373 queries from people with 2+ photos)
| Metric | Value |
|---|---|
| Recall@1 | 96.1% |
| Recall@5 | 98.6% |
| mAP | 0.727 |

## Verification (27,574 genuine and 999,489 impostor pairs)
| Metric | Value |
|---|---|
| ROC AUC | 0.9986 |
| Threshold at 0.1% false-accept rate | 0.554 |
| True-accept rate at that threshold | 94.7% |

## IVF index (106 clusters)
| Clusters searched | Top-1 same as exact search |
|---|---|
| 4 | 87.4% |
| 8 | 93.3% |
| 16 | 97.2% |
