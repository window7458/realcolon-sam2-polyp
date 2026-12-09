# REAL-Colon 전체 시술 영상에서 SAM2로 용종 추적하기

대장내시경 영상 전체(full-procedure)에서 **SAM2**로 용종 하나를 처음부터 끝까지 따라갈 수 있는지 실험했어요. 용종은 시술 중에 화면 밖으로 수십~수백 번 나갔다 들어오기 때문에, 짧은 클립 기준 추적과는 난이도가 완전히 달라요.

- 데이터: [REAL-Colon](https://doi.org/10.6084/m9.figshare.22202866) (CC BY 4.0, `results/*/gt.csv`·`phases/`는 이 데이터에서 만든 파생 라벨) 테스트 영상 3개 (`001-006`, `002-003`, `003-013`), 용종 22개, 평가 프레임 38,226장
- 모델: SAM2.1 hiera base+, SAMURAI, YOLO11s (용종 검출기)
- 실행: Colab GPU (`run_all_A100.ipynb`, T4로도 됨)

## 실험 조건

| 조건 | 프롬프트 | 설명 |
|---|---|---|
| `baseline` | GT 상자 1번 | 첫 등장 프레임에만 GT 상자를 주고 끝까지 전파 |
| `reprompt` | GT 상자, 재등장마다 | 1초(30프레임) 넘게 사라졌다 다시 나오면 GT 상자로 다시 프롬프트 (상한선) |
| `reprompt_sharp` | 〃 | 흐린 프레임(라플라시안 분산 하위 구간)을 SAM2 메모리에 넣지 않음 |
| `reprompt_samurai` | 〃 | SAMURAI (칼만 필터로 마스크·메모리 선택) |
| `det_only` | 없음 | YOLO11 검출 결과만, 추적 없음 |
| `det_reprompt` | 검출기 | GT 대신 검출기 상자로 첫 등장·재등장 프롬프트 |
| `det_reprompt_conf` | 검출기 | 위 + SAM2 신뢰도가 낮으면 검출기로 교체 |

## 주요 결과

**추적** (3개 영상, 22개 용종 프레임 합산, [table1](results/table1_tracking.md))

| 조건 | success@0.5 | success@0.1 | mean IoU | 재발견율 |
|---|---:|---:|---:|---:|
| baseline | 0.050 | 0.083 | 0.046 | 0.108 |
| reprompt | 0.172 | 0.338 | 0.170 | 0.392 |
| reprompt_sharp | 0.173 | 0.325 | 0.166 | 0.386 |
| **reprompt_samurai** | **0.217** | **0.446** | **0.220** | **0.462** |
| det_only | 0.058 | 0.066 | 0.049 | 0.184 |
| det_reprompt | 0.145 | 0.215 | 0.126 | 0.171 |

- GT 상자 하나로는 전체 시술을 거의 못 따라가요(success@0.5 = 5%). 재등장마다 다시 프롬프트하면 3.4배, SAMURAI를 쓰면 4.3배까지 올라가요. 대신 SAMURAI는 용종이 안 보일 때 헛예측 비율이 0.613으로 크게 늘어요.
- 검출기로 프롬프트하면(`det_reprompt`) GT를 전혀 안 쓰고도 GT 재프롬프트 성능의 **84%**까지 나와요. 다만 22개 중 13개만 찾았고, 처음 찾기까지 중앙값 14.7초가 걸려요. ([table7](results/table7_detection.md))
- SAM2 신뢰도로 실패를 예측하기는 어려워요. AUROC가 0.40~0.65 수준이에요. ([table2](results/table2_confidence.md))
- 흐린 프레임을 메모리에서 빼도 효과가 거의 없어요. ([table6](results/table6_blur.md))

**용종 세기** (fragmentation rate, 낮을수록 좋음, [table8](results/table8_counting_fr.md))

- 같은 용종이 몇 개로 쪼개져 세어지는지 봤어요. GT tracklet 입력은 REAL-Colon 용종 세기 논문(TPC, ISBI 2025 / TASC, MICCAI 2025)과 같아요.
- re-ID 없이 38.2 → `reprompt` 25.0 → `reprompt_samurai` **20.9** (1.83배 감소). 논문들은 테스트 영상이 달라서 원래 FR 대신 감소 배수로 비교해야 해요.

**시술 단계(phase)**: 용종 22개 중 21개가 한 단계 안에서만 보였어요(purity 1.0, 나머지 1개 0.98). 그런데 틀린 예측도 대부분 같은 단계 안에서 나와서, 다른 단계 예측을 걸러 내는 필터로 없앨 수 있는 건 많아야 몇 %였어요. ([table3](results/table3_phase_purity.md), [table4](results/table4_phase_filter.md))

그림: [성공률 by 용종](results/fig1_success_per_polyp.png) · [타임라인](results/fig2_timeline.png) · [신뢰도 vs IoU](results/fig3_conf_vs_iou.png)

## 코드

```
polyp/realcolon_sam2.py          baseline / reprompt (REAL-Colon 다운로드, 청크 단위 SAM2 전파, CSV 저장)
polyp/experiments/blur_skip.py   reprompt_sharp
polyp/experiments/samurai.py     reprompt_samurai
polyp/experiments/detector.py    YOLO11 학습(테스트와 겹치지 않는 영상 6+1개) → det_* 조건
polyp/experiments/hybrid_count.py  SAM2 짧은 간격 연결 + ResNet50 re-ID로 용종 세기
polyp/counting_fr.py             fragmentation rate 계산
polyp/analyze.py                 표 · 그림 생성
phases/*.csv                     프레임별 시술 단계
results/                         조건별 프레임 CSV, 표, 그림, 검출기 학습 곡선
```

**실행**: `polyp_study/` 폴더를 Google Drive `MyDrive/`에 두고 Colab에서 `run_all_A100.ipynb`를 **모두 실행**해요. 끊기면 다시 모두 실행하면 끝난 조건은 건너뛰고 이어서 돌아가요.

## 레포에 없는 것

- 모델 가중치: YOLO11 `best.pt`, re-ID `reid_resnet50.pt`, `yolo11s.pt`, re-ID 크롭 `reid_crops.npz`
- REAL-Colon 영상과 학습 배치 이미지(데이터셋 원본)
- 실행 로그 `results/log_*.txt`

위 파일들은 원래 Drive 폴더에 남아 있어요.
