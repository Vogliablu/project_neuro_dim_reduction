# IBU

belief update에 evidence gain **g**, incongruency에 대한 **gamma**,
선택 확률에 **alpha·sigma**를 적용하는 IBU 모델입니다.
기존 분석의 bias=0, kappa=50 모델을 독립 실행 코드로 정리했습니다.

## 구성

| 파일 | 내용 |
| --- | --- |
| `ibu.py` | IBU 전체 모델: 데이터 정렬, belief update, incongruency, alpha/sigma readout, MLE fitting |
| `fit_ibu.py` | CSV 입력으로 subject × role별 독립 fitting |
| `demo_ibu.py` | 실험 데이터 없이 실행하는 합성 예제 |
| `test_ibu.py` | gradient, 역할별 이력, 파라미터 효과 및 fitting 검증 |

RL·logistic 비교, RNN·neural 분석, plotting, bootstrap, CV 실행 파이프라인,
다른 모델 변형 및 원본 코드의 import 의존 파일은 제외했습니다.
원본 분석 폴더는 수정하지 않았습니다.

## 1. g를 적용한 belief update

event 전후의 neural bin이 아니라 **행동 trial 간 belief**를 업데이트합니다.
`L`은 +1 방향을 지지하는 posterior log odds입니다.

```text
p_prior[t] = h + (1 - 2h) * sigmoid(L[t-1])
L_prior[t] = logit(p_prior[t])

evidence[t] = actor_choice[t] * kappa                         if reward = 1
            actor_choice[t] * touched_polls[t] * log(1-p)    if reward = 0

L[t] = clip(L_prior[t] + g * evidence[t], -L_max, L_max)
belief_update[t] = L[t] - L_prior[t]
```

`p=0.15`, `h=0.05`, `kappa=50`으로 고정합니다.
session 시작에서는 prior log odds를 0으로 reset합니다.
clipping은 기존 코드와 동일하게 약 ±27.631입니다.
따라서 clipping이 발생하면 `belief_update`와 `g * evidence`는 다릅니다.

해당 함수: `belief_update()`.

## 2. Incongruency 함수

```text
D_NR[t] = 1(actor_choice[t] != current_choice[t]) * 1(reward[t] == 0)
```

기존 모델의 정의대로 **보상이 없는 incongruent trial**에서만 1입니다.
`gamma * D_NR`는 아래 선택 readout에 더해집니다. belief 자체나 다음 trial의
belief를 변경하지 않습니다. Actor 모델의 gamma는 0으로 고정합니다.

해당 함수: `incongruency()`.

## 3. Alpha·sigma를 적용한 선택 확률

기존 CBM과 같은 Gaussian decision readout을 사용합니다.
`q`는 현재 자기 선택의 반대 방향이 옳을 확률, `Phi`는 표준정규 누적분포입니다.

```text
q[t] = sigmoid(-current_choice[t] * L[t])
z[t] = alpha * Phi_inverse(q[t])
       + (alpha - 1) / (sigma * sqrt(max(evidence_count[t], 1)))
       + gamma * D_NR[t]
P(switch_next[t]) = Phi(z[t])
```

계산 안정성을 위해 q와 출력 확률을 `[1e-10, 1-1e-10]` 범위로 제한합니다.
readout의 고정 bias는 0입니다. evidence count는 자기 선택을 유지한 연속
nonreward trial 수이며 reward, 자기 선택 변경, session 시작에서 reset합니다.
이 count는 token 수나 Actor 선택 기준 NR history와 다른 변수입니다.

해당 함수: `switch_readout()`.

## Fitting 단위 및 파라미터

각 **subject × target role**에 독립적인 파라미터를 fitting합니다.

| 파라미터 | Actor | Observer | 범위 |
| --- | --- | --- | --- |
| sigma | 추정 | 추정 | 0.01–10 |
| alpha | 추정 | 추정 | 0.001–1 |
| g | 추정 | 추정 | 0.02–20 |
| gamma | 0 고정 | 추정 | 제한 없음 |

각 모델은 두 역할을 모두 포함한 해당 subject의 전체 시간 순서에서 belief를
계산한 뒤 target role의 likelihood만 선택합니다. 역할 변경 시 reset하거나
서로 다른 역할 모델의 posterior를 이어 붙이지 않습니다.
두 개체에서는 총 자유 파라미터가 14개입니다.
추정은 analytic gradient를 이용한 multi-start L-BFGS-B MLE입니다.
optimizer 내부 theta 순서는 `[log(sigma), alpha, g, gamma]`이며, 저장되는
sigma는 원래 양수 스케일입니다. 이전 7차원 theta 배열과 직접 호환되지 않습니다.

## 설치 및 예제

Python 3.10 이상:

```bash
python -m pip install -r requirements.txt
python demo_ibu.py
python -m unittest test_ibu -v
```

합성 예제의 파라미터는 설명용이며 실제 fitting 결과가 아닙니다.

## 실제 행동 CSV fitting

다음 열을 가진 **완전한 행동 이력**을 입력합니다. 한 행은 subject × trial입니다.

```text
source_file, subject, trial_num, role,
actor_choice, current_choice, reward, touched_polls
```

- `source_file`: session 구분 키. 파일을 실제로 열지는 않습니다.
- `role`: `Actor` 또는 `Observer`, choice는 −1/+1, reward는 0/1.
- `trial_num`: 원래 trial 번호. `touched_polls`: 해당 trial의 token 수.
- `actual_switch_next`: 선택 입력. 있으면 원래 0/1 target을 그대로 사용하며,
  없는 target은 빈 값으로 둡니다. 열이 없으면 같은 session의 바로 다음
  trial 번호가 연속인 경우에만 자기 선택 변화로 계산합니다.
- `ibu_evidence_count`: 선택 입력. 기존 분석에서 계산한 count를 명시할 수 있습니다.
  생략하면 위의 자기 선택·reward 규칙으로 완전한 이력에서 계산합니다.

기존 `iom_trialwise.csv`도 필수 열을 포함하므로 직접 사용할 수 있습니다.
기존 fitting과 정확한 count를 유지하려면 원본 `cbm_evidence_count` 열의 이름을
입력 사본에서 `ibu_evidence_count`로 바꿔 전달할 수 있습니다.
다른 모델에서 계산한 belief 열은 입력으로 사용하지 않습니다.
neural 결측치나 target role을 기준으로 먼저 trial을 삭제하면 안 됩니다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python fit_ibu.py --trials data/iom_trialwise.csv --out results/IBU --n-starts 8 --seed 42
```

출력은 `ibu_parameters.csv`, `ibu_predictions.csv`, `ibu_optimization.csv`,
`ibu_run_info.json`입니다. prediction 각 행에는 해당 역할의 독립 모델에서
계산한 prior/posterior/update, incongruency, switch probability가 저장됩니다.
마지막 trial 등 target이 없는 행도 causal history와 prediction에 남습니다.
CLI는 입력 전체를 fitting하는 **in-sample MLE**입니다. OOF/CV 결과가 아닙니다.

`IBUParameters`, `prepare_sequence()`, `fit()`, `predict()`를 직접 호출해
다른 분석에서도 사용할 수 있습니다. CV를 구현할 때는 완전한 sequence를
유지하고 `IBUSequence.mask`에서 학습 likelihood target만 선택해야 합니다.

## 원본과의 관계

기존 IBU의 고정 bias=0, kappa=50, 별도 NR-history 항=0 및 Observer
incongruency readout 모델을 재구성했습니다. 모델 수식과 parameter bounds를
유지했으며 multi-start 초기화는 간결한 독립 구현을 사용합니다. 따라서 새로
fitting한 최적화 경로나 파라미터가 저장된 과거 fit과 동일하다고 보장하지 않습니다.
검증 범위와 기존 구현 대비 수치 비교 결과는 `validation.json`에 기록합니다.
실험 데이터·학습 결과는 포함하지 않으며 원본 MIT LICENSE를 유지했습니다.
