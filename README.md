# Pi0.5 Analyzer

> [!TIP]
> **🤖 AI로 바로 설치하기 — [AGENTS.md](AGENTS.md) 지원**
> Claude Code 같은 AI 코딩 도구에 아래 한 줄만 붙여 넣으세요. AI가 [AGENTS.md](AGENTS.md)를 읽고 openpi 폴더를 찾아 확인한 뒤 GUI를 띄웁니다.
>
> ```
> https://github.com/Seungtae451/pi0.5_analyzer/blob/main/AGENTS.md 읽고 그대로 따라서 설치하고 실행해 줘
> ```

**openpi로 학습한 π0.5 (pi0 포함, JAX) 체크포인트를 브라우저 화면 하나로 검사하는 도구입니다.**
action projection 가중치에 튀는 값이 있는지 먼저 보여 주고, 내 LeRobot 데이터셋으로 open-loop 테스트를 돌려 예측 action과 기록된 action을 겹쳐 그립니다.

> "30k step 학습했는데 로봇이 한 관절만 이상하게 움직여."
>
> → **Weight 분석**: `action_out_proj/kernel` 의 3번 차원 norm 이 다른 차원보다 robust z +40 으로 튐, norm_stats 의 3번 차원 q99−q01 = 0
> → **Open-loop 테스트**: 3번 차원만 MAE 가 다른 차원의 30배, 추론 시점별 그래프에서 어느 구간부터 틀리는지 확인

![openpi](https://img.shields.io/badge/openpi-JAX_checkpoint-333) ![LeRobot](https://img.shields.io/badge/LeRobot-v2.1-ffcc4d) ![offline](https://img.shields.io/badge/network-offline-2ea44f) ![stdlib GUI](https://img.shields.io/badge/GUI-127.0.0.1:7889-5b9dff)

| Weight 분석 | Open-loop 테스트 |
|---|---|
| ![weights](docs/screen_weights.png) | ![openloop](docs/screen_openloop.png) |
| 공개 `pi05_libero` 를 `pi05_base` 와 비교 | 셀프 테스트용 가짜 모델 (학습 안 된 무작위 가중치, 3번 차원에 심어 둔 이상치) |

---

## 무엇을 해 주나요

| | |
|---|---|
| ⚠️ **이상한 값부터 보여 줌** | `action_in_proj`, `action_out_proj`, `time_mlp_in/out` (pi0 는 `action_time_mlp_*`, `state_proj`) 의 텐서마다 mean / std / \|max\| / p99(\|x\|) / max \|z\| 를 계산해서, 평균에서 멀리 떨어진 값이 있는 텐서를 위로 올리고 "먼저 볼 것" 목록에 심각도 순으로 적습니다. |
| 📊 **action 차원별로 쪼개 보기** | action projection 은 action 차원(기본 32)마다 행/열 norm 을 막대로 그리고, 다른 차원과 비교한 robust z(중앙값·MAD 기준)가 큰 차원에 빨간 테두리를 칩니다. 로봇 차원(norm_stats 길이, 예: 7)과 패딩 차원은 따로 비교합니다. |
| 🔁 **기준 체크포인트와 비교** | `pi05_base` 같은 기준 체크포인트를 고르면 텐서별·차원별로 ‖W−W₀‖/‖W₀‖ 를 보여 줍니다. 파인튜닝으로 특정 차원만 크게 바뀌었는지 바로 보입니다. |
| 🧮 **정규화 통계 검사** | 체크포인트 `assets/*/norm_stats.json` 에서 std 또는 q99−q01 이 0에 가까운 차원을 찾습니다. pi0.5 는 quantile 정규화를 써서, 데이터에서 거의 안 움직인 관절이 있으면 정규화 값이 폭주합니다. |
| 🤖 **Open-loop 테스트** | 내 openpi 코드의 config 그대로 (`create_trained_policy`, repack/data/model transform) 정책을 만들고, 데이터셋 프레임마다 action chunk 를 예측해 기록된 action 과 비교합니다. 차원별 MAE / RMSE / 첫 step MAE / nMAE, horizon step 별 오차, 추론 시점별 오차를 그립니다. noise seed 를 고정해서 체크포인트끼리 공정하게 비교됩니다. |
| 🔒 **사내 오프라인** | GUI 는 Python 표준 라이브러리만 쓰고 `127.0.0.1` 에서만 열립니다. 분석은 이미 학습에 쓰던 openpi 가상환경으로 돌려서 새로 받을 패키지가 없습니다. |

## 빠른 시작

필요한 것: 학습에 쓴 **openpi 폴더**(그 안의 `.venv`), **체크포인트 step 폴더**, open-loop 용 **LeRobot 데이터셋 폴더**.

```bash
git clone https://github.com/Seungtae451/pi0.5_analyzer.git && cd pi0.5_analyzer
bash scripts/check_openpi.sh ~/openpi      # openpi 가상환경이 쓸 수 있는지 확인 (선택)
bash scripts/run_gui.sh                     # http://127.0.0.1:7889/
```

이미 받아 둔 경우 `git pull` 만 하면 됩니다 (토크나이저 같은 오프라인용 파일도 같이 받아집니다). 설정은 저장소 폴더의 `settings.json`, 작업 결과는 `runs/` 에 남아 pull 해도 지워지지 않습니다.

- 설치할 것이 없습니다. GUI 는 시스템 `python3` (3.8 이상) 로 뜨고, 분석은 `<openpi>/.venv/bin/python` 으로 돕니다.
- 화면 없는 GPU 서버라면 `bash scripts/run_gui.sh --no-browser` 로 띄우고 내 PC 에서 `ssh -L 7889:127.0.0.1:7889 <서버>` 후 브라우저로 `http://127.0.0.1:7889/`.

## 사용법

1. 왼쪽 **설정**에 경로를 넣거나 **찾기**로 고릅니다 (서버의 폴더를 탐색, 체크포인트·데이터셋·openpi 폴더에는 표시가 붙음).
   - **openpi 폴더**: 학습에 쓴 openpi 코드. python 칸을 비우면 `<openpi>/.venv/bin/python` 을 씁니다.
   - **train config**: **목록**을 누르면 openpi 에 등록된 config 가 나옵니다 (예: `pi05_my_robot`). config 를 따로 `.py` 파일에 정의했다면 `path/to/file.py:변수이름`.
   - **체크포인트**: `checkpoints/<config>/<exp>/<step>` 폴더 (`params/` 가 있는 곳). run 폴더를 고르면 step 목록이 나옵니다.
   - **기준 체크포인트** (선택): 예를 들어 `~/.cache/openpi/openpi-assets/checkpoints/pi05_base`.
2. **Weight 분석** → **분석 시작**. CPU 로 focus 텐서만 읽어서 수 초면 끝납니다. "먼저 볼 것"의 항목을 누르면 해당 텐서의 차원별 그래프·히스토그램·가장 튀는 값 20개가 나옵니다.
3. **Open-loop 테스트** → 에피소드(`0,3,5-7` 또는 `all`)와 추론 간격을 정하고 **테스트 시작**. 처음 추론에서 JIT 컴파일로 1~2분 걸리고, 이후 4090 기준 한 번에 수십~수백 ms 입니다. 결과는 에피소드가 끝날 때마다 갱신됩니다.
4. 작업은 `runs/<시각>_<종류>_<체크포인트>/` 에 `result.json`, `log.txt` 로 남고, 왼쪽 **작업** 목록에서 다시 열 수 있습니다.

### 인터넷이 막힌 사내 서버에서

openpi 는 처음 쓸 때 PaliGemma 토크나이저(`gs://big_vision/paligemma_tokenizer.model`, 약 4 MB)를 인터넷에서 받아 `~/.cache/openpi/` 에 둡니다. 서버가 `storage.googleapis.com` 에 못 나가면 open-loop 가 `ClientConnectorError ... storage.googleapis.com:443` 로 멈춥니다. 분석기는 기본으로 오프라인 모드로 돌며:

- 토크나이저는 왼쪽 **토크나이저 파일** 칸에서 고른 파일 → `~/.cache/openpi/big_vision/paligemma_tokenizer.model` (또는 `$OPENPI_DATA_HOME` 아래) → 체크포인트·openpi 폴더 근처 → 이 저장소에 들어 있는 [`third_party/paligemma/paligemma_tokenizer.model`](third_party/paligemma/README.md) 순으로 찾습니다. 그래서 `git clone` / `git pull` 만 하면 따로 받을 것이 없습니다. 이 파일은 [Gemma Terms of Use](https://ai.google.dev/gemma/terms) 를 따릅니다.
- config 가 `gs://openpi-assets/...` 의 norm stats 를 가리켜도 받지 않고 건너뜁니다. 정책은 체크포인트 안 `assets/` 의 norm stats 를 씁니다.
- 그 밖에 openpi 가 인터넷에서 받으려는 파일이 있으면 어떤 파일인지 화면 위에 적고 멈춥니다.

### norm stats 를 못 찾을 때

Open-loop 는 학습 때 쓴 정규화 통계를 이 순서로 찾습니다: ① 체크포인트 `assets/<asset_id>/norm_stats.json` (학습이 저장한 것, openpi 기본) → ② 체크포인트 `assets/` 안에 하나뿐인 `norm_stats.json` (config 의 asset_id 이름이 달라도) → ③ openpi 폴더의 `assets/<config>/<asset_id>/` (`scripts/compute_norm_stats.py` 가 쓰는 곳).
다른 PC 에서 학습했다면 체크포인트를 옮길 때 `params/` 와 함께 `assets/` 폴더도 복사해야 합니다. 셋 다 없으면 **norm stats 없으면 데이터셋으로 계산** 을 켜고 돌리면 고른 데이터셋으로 계산해서 씁니다 (`runs/<작업>/norm_stats/` 에 저장). 학습 데이터와 같은 데이터셋이면 거의 같지만 학습 때 값과 정확히 같지는 않으니, 결과 화면에 "⚠ 이 데이터셋으로 계산한 값"으로 표시됩니다.

### 결과 읽는 법

- **max |z|**: (값 − 평균) / 표준편차의 최댓값. 학습된 큰 행렬은 원래 꼬리가 길어서 6~15 는 흔합니다 (공개 `pi05_libero` 의 `time_mlp_out/kernel` 이 13.6). 수십 이상이거나 **|max|/p99** 가 10배를 넘으면 하나의 값이 튄 것입니다.
- **차원별 robust z**: 같은 텐서 안에서 한 action 차원만 norm 이 다른 경우. 그리퍼처럼 단위가 다른 차원은 원래 조금 다릅니다 (`pi05_libero` 의 6번 그리퍼 차원 +8). 기준 체크포인트 대비 변화율 그래프와 같이 보세요.
- **nMAE**: MAE 를 그 차원의 에피소드 내 움직임 범위로 나눈 값. 거의 안 움직이는 차원은 nMAE 가 과장될 수 있습니다.
- 예측과 기록은 정책의 output transform(역정규화, delta→absolute)을 거친 같은 단위로 비교합니다. 예측 차원과 데이터셋 차원 중 작은 쪽까지만 비교합니다.

## 지원 범위

- **체크포인트**: openpi JAX(orbax) 체크포인트. 학습 중 저장된 `params/` (nnx `value` 꼬리 포함)와 공개 체크포인트 모두. PyTorch(`model.safetensors`) 체크포인트도 open-loop 는 openpi 가 그대로 읽지만 Weight 분석은 아직 orbax 만 지원합니다.
- **데이터셋**: openpi 가 쓰는 lerobot 버전이 읽을 수 있는 LeRobot 데이터셋 (openpi 기본 핀은 v2.1).
- **모델**: pi0.5, pi0. (pi0-FAST 는 action projection 이 없어서 Weight 분석의 focus 가 비고, open-loop 는 동작합니다.)

## 더 보기

- [AGENTS.md](AGENTS.md): AI 에이전트용 설치·실행 절차
- [DESIGN.md](DESIGN.md): 설계 결정, 참고한 도구, 검증한 것과 남은 위험
- 셀프 테스트: `python3 -m pi05_analyzer.app --selftest`, 가짜 체크포인트 만들기: `tests/make_fake.py`
