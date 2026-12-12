# Poker AI MVP

첨부 설계안을 실행 가능한 첫 버전으로 옮긴 **오프라인 연습용 2인 노리밋
텍사스 홀덤 AI**입니다. 각 핸드는 100BB에서 시작하며 PokerKit 0.7.7이
규칙, 합법 베팅 범위, 런아웃, 팟과 칩 정산을 담당합니다.

정책에 전달되는 경계는 항상 `Observation -> Decision`입니다.
`Observation`에는 내 패와 공개 정보만 있고 상대 패와 남은 덱은 구조적으로
들어갈 수 없습니다.

## 현재 구현된 범위

- 헤즈업 리버의 가중 상대 레인지 전수 계산, 그 외에는 상대 1~9명의 몬테카를로 에쿼티
- `10^15` 정수 질량 상대 레인지, 카드 블로커 제거, 공개 이벤트 기반 베이지안 갱신
- 상황별 체크 또는 폴드·콜과 최소/0.5팟/1팟/올인 `raise_to` 후보 생성
- 행동별 순칩 EV와 불확실성 비교
- PokerKit 기반 2인 100BB 한 핸드 자동 진행 및 정확한 정산
- 동일한 softmax 행동 모델을 공유하는 tight/calling/aggressive/balanced/random 기준 상대
- 판단 로그가 참조하는 내용 해시 기반 gzip 레인지 스냅샷과 PokerKit PHH 재생 기록
- 좌석을 번갈아 평가하는 bb/100 및 95% 신뢰구간 보고
- 확장 전 학습 파이프라인 검증용 Kuhn poker CFR
- 화면 입력용 타입 경계(실제 화면 캡처/클릭은 의도적으로 미구현)

```mermaid
flowchart LR
    A[PokerKit hidden state] --> B[public Observation]
    B --> C[opponent range]
    B --> D[legal candidates]
    C --> E[equity + action rollout]
    D --> E
    E --> F[Decision + EV/CI]
    F --> A
    F --> G[JSONL audit]
```

## 설치

Python 3.11 이상이 필요합니다.

```bash
cd pokerai-Demo
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

## 빠른 사용법

### 1. 에쿼티 계산

```bash
.venv/bin/poker-ai equity \
  --hero As Qs \
  --board Jh 7d 2c \
  --opponents 1 \
  --simulations 10000 \
  --seed 42
```

MC 결과에는 승·무·패 확률의 Wilson 95% 구간, 팟 분할을 반영한 에쿼티의
Hoeffding 95% 구간과 재현용 시드가 나옵니다. 헤즈업 리버에서는 내 패와 보드에
막히지 않은 상대 패를 전부 평가합니다(최대 990조합). 이때 승·무·패 횟수는
조합 수이며 확률과 에쿼티는 레인지 가중치를 반영합니다. 결과에 `exact=true`,
`enumeration_count`, `simulations=0`, `seed=null`을 기록합니다.

두 패를 지정한 검증용 전수 계산은 별도 명령으로 실행합니다. 아래 예시는 턴에서
남은 리버 44장을 확인합니다. 보드를 생략하면 1,712,304개 보드를 모두 계산합니다.

```bash
.venv/bin/poker-ai verify-equity --hero As Ah --villain Kc Kd --board 2c 4d 6h 8s
```

### 2. 한 의사결정 비교

입력 금액은 모두 정수 칩이며 `100칩 = 1BB`입니다. 레이즈는 추가 금액이
아닌 **현재 스트리트의 총 `raise_to`**입니다.

```bash
.venv/bin/poker-ai advise \
  --hero As Qs \
  --board Jh 7d 2c \
  --pot 3000 \
  --call-cost 1000 \
  --hero-stack 9000 \
  --villain-stack 8000 \
  --hero-contribution 0 \
  --villain-contribution 1000 \
  --min-raise-to 2000 \
  --max-raise-to 9000 \
  --opponent calling \
  --simulations 10000 \
  --rollouts 2000 \
  --hero-policy-master-seed 42 \
  --audit decisions.jsonl
```

출력에는 선택 행동, 후보별 평균 EV와 신뢰구간, 에쿼티, 계산 시간과 시드가
들어갑니다. 각 구간에는 계산 방법, 신뢰수준, 다중 비교 보정 여부가 붙습니다.

`--audit decisions.jsonl`로 저장하면 같은 위치에 `decisions.jsonl.snapshots/`
폴더가 생깁니다. 로그 파일과 스냅샷 폴더를 함께 보관하면 같은 코드와 실행 환경에서
특정 판단을 다시 계산할 수 있습니다.

```python
from poker_ai.audit_replay import replay_decision
from poker_ai.logging import read_audit_records

for record in read_audit_records("decisions.jsonl"):
    decision = replay_decision(record, "decisions.jsonl.snapshots")
    print(record["observation"]["decision_id"], decision.action)
```

`replay_decision`은 스냅샷의 내용 해시를 확인한 후 에쿼티, 각 후보의 EV와
선택 행동을 기록과 대조합니다. `rng.rollouts`에는 후보별 난수 용도와 표본
번호 범위가 있습니다. `rollout_seed_at(record["rng"], "call", "rollout_response", 0)`
으로 첫 콜 표본의 시드를 복원할 수 있습니다. 미완성 보드에서 쇼다운까지 간
표본만 런아웃 시드를 소비합니다. 정책은 최대 평균 EV로 행동을 결정하므로
`actual_action_seed`는 할당된 값이고 `actual_action_rng_used`는 `false`입니다.

중간에 쓰기가 끊긴 로그는 마지막 줄 번호를 보고하고 추가 기록을 중단합니다.
이전 스키마 2 로그도 읽을 수 있으며, 난수 정보나 스냅샷 정책 ID가 빠진
레코드를 재현하려 하면 누락 오류를 표시합니다.

### 3. 한 핸드 자동 플레이

```bash
.venv/bin/poker-ai play \
  --hero-index 1 \
  --opponent aggressive \
  --environment-master-seed 17 \
  --hero-policy-master-seed 18 \
  --villain-policy-master-seed 19 \
  --simulations 2000 \
  --audit hand-decisions.jsonl
```

간단한 결과만 보려면 `--compact`를 추가합니다. 전체 출력에는 PokerKit PHH
기록이 포함되어 동일한 핸드와 행동을 다시 검사할 수 있습니다.

### 4. 기준선 상대 평가

```bash
.venv/bin/poker-ai evaluate \
  --hands 100 \
  --opponent calling \
  --environment-master-seed 1000 \
  --hero-policy-master-seed 2000 \
  --villain-policy-master-seed 3000 \
  --simulations 1000
```

환경·hero 정책·villain 정책 난수는 서로 다른 마스터 시드에서 파생합니다.
같은 덱 시드를 두 좌석에 번갈아 배정하고, 평균 핸드 수익과 bb/100에 95%
신뢰구간을 붙입니다. 적은 핸드의 bb/100은 변동성이 매우 크므로 성능 결론을
내리기보다 파이프라인 점검용으로 사용해야 합니다.

### 5. 작은 게임에서 CFR 검증

```bash
.venv/bin/poker-ai train-kuhn --iterations 10000
```

## 테스트

```bash
.venv/bin/python -m pytest
```

테스트는 다음을 포함합니다.

- 잘못된 카드와 카드 중복 거부, 휠 스트레이트/키커/무승부 평가
- 고정 시드 재현, 가중 레인지 샘플링, 1~9인 팟 분할
- 같은 공개 관측에서 숨은 상대 패가 정책 입력에 나타나지 않는지 확인
- PokerKit 합법 레이즈 범위, 잘못된 액션의 원자적 거부
- 폴드·올인 자동 런아웃, 칩 보존과 제로섬 정산
- JSON 직렬화/JSONL 기록, 전체 한 핸드와 소규모 매치 통합 실행

## 구조

| 파일 | 책임 |
|---|---|
| `environment.py` | PokerKit 게임 상태, 진행, 정산, 공개 관측 생성 |
| `observation.py` | 숨은 정보가 없는 불변 입력 DTO |
| `equity.py` | 헤즈업 리버 전수 계산, 그 외 승/무/패와 split-pot 에쿼티 몬테카를로 |
| `equity_validation.py` | 검증용 고정 패 대 고정 패 보드 열거 |
| `ranges.py` | 상대 패 확률분포와 베이지안 갱신 |
| `range_snapshots.py` | 양자화 레인지의 압축·내용 주소 저장과 무결성 검증 |
| `actions.py` | 합법 행동 추상화와 `raise_to` 크기 |
| `rollout.py` | 상대 폴드/콜과 쇼다운의 공개정보 롤아웃 |
| `policy.py` | 행동별 EV·CI 비교와 최종 선택 |
| `agent.py` | 레인지·에쿼티·정책·감사 로그 연결 |
| `simulation.py` | 한 핸드 및 기준선 매치 오케스트레이션 |
| `evaluate.py` | bb/100과 95% 신뢰구간 |
| `train.py` | Kuhn poker CFR 검증 구현 |
| `screen_adapter.py` | 향후 허용된 연습 화면 입력용 프로토콜 |

## 중요한 한계

- 레이즈 후보마다 가중 레인지에서 상대 패를 뽑아 폴드·콜을 결정합니다.
  콜하면 같은 패로 남은 보드를 뽑고, 쇼다운에서 실제로 경쟁한 칩을 정산합니다.
  재레이즈와 이후 스트리트의 추가 베팅은 생략합니다. 체크·콜·레이즈의
  95% t 구간은 이 가정에서 발생하는 표본 오차를 나타냅니다.
- 가중 레인지는 현재 헤즈업 계산에 적용됩니다. 다인 에쿼티는 균등 범위에서
  카드 중복 없이 공동 샘플링합니다.
- `screen_adapter.py`는 인터페이스만 제공합니다. 온라인 포커 화면 인식,
  자동 클릭, 실시간 보조 기능은 포함하지 않습니다.
- 실제 서비스에서 이런 도구를 쓰면 서비스 약관 또는 관할 법률을 위반할 수
  있습니다. 이 프로젝트는 허용된 오프라인 연습·연구 환경에서만 사용하세요.

PokerKit API는 [공식 문서](https://pokerkit.readthedocs.io/en/stable/)를
기준으로 고정했습니다.
