# REAL-Colon 전체 시술 영상에서 SAM2로 용종 추적

대장내시경 전체 시술(full-procedure) 영상에서 SAM2로 용종 하나를 처음부터 끝까지 추적할 수 있는지 실험함. 용종은 시술 중 화면 밖으로 수십~수백 번 나갔다 들어오기 때문에 짧은 클립 기준의 추적과는 난이도가 크게 다름.

- 데이터: [REAL-Colon](https://doi.org/10.6084/m9.figshare.22202866) (CC BY 4.0). `results/*/gt.csv`와 `phases/`는 이 데이터에서 만든 파생 라벨임. 테스트 영상 3개(`001-006`, `002-003`, `003-013`), 용종 22개, 평가 프레임 38,226장
- 모델: SAM2.1 hiera base+, SAMURAI, YOLO11s(용종 검출기)
- 실행 환경: Colab GPU(`run_all_A100.ipynb`, T4에서도 동작)

## 실험 조건

| 조건 | 프롬프트 | 설명 |
|---|---|---|
| `baseline` | GT 상자 1회 | 첫 등장 프레임에만 GT 상자를 주고 끝까지 전파 |
| `reprompt` | 재등장마다 GT 상자 | 1초(30프레임) 이상 사라졌다 다시 나타나면 GT 상자로 다시 프롬프트(상한선) |
| `reprompt_sharp` | 위와 동일 | 흐린 프레임(라플라시안 분산 하위 구간)을 SAM2 메모리에 넣지 않음 |
| `reprompt_samurai` | 위와 동일 | SAMURAI(칼만 필터로 마스크·메모리 선택) |
| `det_only` | 없음 | YOLO11 검출 결과만 사용, 추적 없음 |
| `det_reprompt` | 검출기 상자 | GT 대신 검출기 상자로 첫 등장·재등장 시 프롬프트 |
| `det_reprompt_conf` | 검출기 상자 | 위 조건에 더해 SAM2 신뢰도가 낮으면 검출기 상자로 교체 |

## 결과

### 추적 ([table1](results/table1_tracking.md), 3개 영상·22개 용종 프레임 합산)

| 조건 | success@0.5 | success@0.1 | mean IoU | 재발견율 |
|---|---:|---:|---:|---:|
| baseline | 0.050 | 0.083 | 0.046 | 0.108 |
| reprompt | 0.172 | 0.338 | 0.170 | 0.392 |
| reprompt_sharp | 0.173 | 0.325 | 0.166 | 0.386 |
| reprompt_samurai | 0.217 | 0.446 | 0.220 | 0.462 |
| det_only | 0.058 | 0.066 | 0.049 | 0.184 |
| det_reprompt | 0.145 | 0.215 | 0.126 | 0.171 |

- GT 상자 하나로는 전체 시술을 거의 추적하지 못함(success@0.5 0.050). 재등장마다 다시 프롬프트하면 3.4배, SAMURAI를 적용하면 4.3배까지 올라감. 다만 SAMURAI는 용종이 보이지 않을 때의 오검출 비율이 0.613으로 크게 늘어남.
- GT 없이 검출기로 프롬프트한 경우(`det_reprompt`) GT 재프롬프트 성능의 84%를 달성함. 단, 22개 중 13개만 찾았고 첫 검출까지 중앙값 14.7초가 걸림([table7](results/table7_detection.md)).
- SAM2 신뢰도로 추적 실패를 예측하기는 어려움(AUROC 0.40~0.65, [table2](results/table2_confidence.md)).
- 흐린 프레임을 메모리에서 제외해도 효과가 거의 없음([table6](results/table6_blur.md)).

### 용종 개수 세기 ([table8](results/table8_counting_fr.md), fragmentation rate, 낮을수록 좋음)

- 같은 용종이 몇 개로 나뉘어 세어지는지 측정함. 입력은 REAL-Colon 용종 세기 논문(TPC, ISBI 2025 / TASC, MICCAI 2025)과 같은 GT tracklet을 사용함.
- re-ID 없음 38.2, `reprompt` 25.0, `reprompt_samurai` 20.9로 1.83배 감소함. 논문들과는 테스트 영상이 달라 FR 값 대신 감소 배수로 비교해야 함.

### 시술 단계

용종 22개 중 21개가 한 단계 안에서만 나타남(purity 1.0, 나머지 1개 0.98). 그러나 오예측도 대부분 같은 단계 안에서 발생해, 다른 단계의 예측을 거르는 필터로 줄일 수 있는 양은 몇 % 수준에 그침([table3](results/table3_phase_purity.md), [table4](results/table4_phase_filter.md)).

그래프: [용종별 성공률](results/fig1_success_per_polyp.png), [타임라인](results/fig2_timeline.png), [신뢰도와 IoU](results/fig3_conf_vs_iou.png)

## 코드

```
polyp/realcolon_sam2.py            baseline, reprompt (REAL-Colon 다운로드, 청크 단위 SAM2 전파, CSV 저장)
polyp/experiments/blur_skip.py     reprompt_sharp
polyp/experiments/samurai.py       reprompt_samurai
polyp/experiments/detector.py      YOLO11 학습(테스트와 겹치지 않는 영상 6+1개), det_* 조건
polyp/experiments/hybrid_count.py  SAM2 단기 연결 + ResNet50 re-ID로 용종 개수 세기
polyp/counting_fr.py               fragmentation rate 계산
polyp/analyze.py                   표, 그래프 생성
phases/*.csv                       프레임별 시술 단계
results/                           조건별 프레임 CSV, 표, 그래프, 검출기 학습 곡선
```

실행: `polyp_study/` 폴더를 Google Drive `MyDrive/`에 두고 Colab에서 `run_all_A100.ipynb`를 모두 실행함. 세션이 끊기면 다시 모두 실행하면 완료된 조건은 건너뛰고 이어서 진행됨.

## 포함하지 않은 파일

- 모델 가중치: YOLO11 `best.pt`, re-ID `reid_resnet50.pt`, `yolo11s.pt`, re-ID 크롭 `reid_crops.npz`
- REAL-Colon 영상과 학습 배치 이미지(데이터셋 원본)
- 실행 로그 `results/log_*.txt`
