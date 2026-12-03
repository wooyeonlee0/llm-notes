---
layout: default
title: "Attention #3 — RoPE와 long context: 위치를 회전시킨다는 것"
nav: blog
---

# Attention #3: RoPE와 long context — 위치를 회전시킨다는 것

Attention은 토큰 집합을 보는 연산이라 **순서를 모른다**. QK 내적은 "어떤 내용이 있나"만 비교할 뿐, "어디 있나"는 알 수 없다.
그래서 위치 정보를 따로 넣어야 하는데, 그 방식이 **long context 서빙의 난제(학습 길이 이상으로 늘리기)와 KV cache 처리**에 직결된다.

## 1. 원래 방식: Sinusoidal Positional Encoding — 위치 벡터를 "더한다"

원 논문(Vaswani 2017)은 sinusoidal positional encoding을 임베딩에 **더했다**. 먼저 Attention #1의 경로에서 보면, position vector $p(pos)$는 **QKV projection 전에** 들어간다.

![Sinusoidal PE가 QKV projection 전에 입력에 더해지는 경로](assets/attention-03-sinusoidal-insertion.svg)

이제 그 $p(pos)$를 어떻게 만드는지 보자. 위치 $pos$, 차원 쌍 index $i$, model hidden size $d_{\text{model}}$에 대해 다음과 같이 정한다:

$$PE_{(pos,2i)} = \sin(pos/10000^{2i/d_{\text{model}}}), \qquad PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_{\text{model}}})$$

여기서 **$pos$는 token position**, **$i$는 embedding dimension의 pair index**다. $2i$와 $2i+1$은 같은 쌍의 두 component다. **짝수 dimension은 sin, 홀수 dimension은 cos**를 써서, 각 position에 서로 다른 sin/cos signature를 만든다. $10000^{2i/d_{\text{model}}}$는 frequency scaling이라, $i$가 작을수록 값이 빠르게 변하고, 클수록 느리게 변한다. 즉 **한 position에도 여러 주파수의 sin/cos 패턴이 들어가서, position마다 다른 signature가 된다.**

여기서 **$10000$은 frequency scaling base**다. 차원 쌍들이 어떤 frequency 범위를 가질지 정하는 고정 상수이지, **max context length나 반복 주기를 뜻하는 값은 아니다.**

![sinusoidal positional encoding — pos와 i를 대입해 얻는 sin/cos 값과 position vector](assets/attention-03-sinusoidal-pe.svg)

그림의 **4개 칸은 설명을 위한 toy dimension**이다. $[0,0,1,1]$처럼 4개 숫자로 된 vector를 4차원이라고 부르며, 각 칸은 독립적인 scalar component다. 실제 원 논문은 $d_{\text{model}}=512$를 사용하지만, 그림을 그리기 쉽게 4개만 보여준 것이다. **4라는 숫자 자체에 특별한 의미는 없다.**

위의 값들은 position을 대입해 얻는 값이다. toy dimension $d_{\text{model}}=4$에서는 $i=0,1$ 두 쌍이 있고, 각 쌍의 denominator는 $10000^0=1$과 $10000^{2/4}=100$이다. 따라서 vector는 **$[\sin(pos),\cos(pos),\sin(pos/100),\cos(pos/100)]$** 순서가 된다.

| pos | $\sin(pos)$ | $\cos(pos)$ | $\sin(pos/100)$ | $\cos(pos/100)$ |
|---:|---:|---:|---:|---:|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.84 | 0.54 | 0.01 | ≈1 |
| 2 | 0.91 | -0.42 | 0.02 | ≈1 |
| 100 | -0.51 | 0.86 | 0.84 | 0.54 |
| 1000 | 0.83 | 0.56 | -0.54 | -0.84 |

표의 **0.84나 -0.42 같은 값 자체에 특별한 의미는 없다.** 중요한 것은 pos마다 다른 signature가 된다는 점이다. 같은 단어라도 pos가 다르면 $x+p(pos)$가 달라지므로 attention score도 달라지고, 모델은 그 차이를 이용해 순서와 상대 위치를 학습한다. 그림에서는 이것을 각 token의 word embedding에 **element-wise로 더한다.**

![pos에 따른 고주파와 저주파 sin/cos 값의 변화](assets/attention-03-pe-frequency.svg)

그래프로 보면 차이가 더 분명하다. **고주파는 pos가 조금만 바뀌어도 값이 크게 흔들리고, 저주파는 pos를 크게 늘려야 의미 있게 바뀐다.** 이 둘이 서로 다른 스케일의 위치 신호를 준다.

**다만 sinusoidal PE는 input embedding에 더해지는 절대 위치 신호다.** 그 신호를 모델이 학습해 사용하는 방식이고, **RoPE처럼 Q/K에 직접 상대 위치 회전을 넣는 구조는 아니다.** RoPE는 회전된 Q/K의 내적에서 상대 위치가 더 명시적으로 드러나므로, 다음 절에서는 그 차이를 본다.

## 2. RoPE: 더하지 말고 "돌린다"

§1에서는 position vector를 embedding에 **더했다**. RoPE(Rotary Position Embedding)는 다르게, **Q와 K의 방향을 position에 따라 회전시킨다.** 한 문장으로 요약하면: **Q/K를 2D pair로 나누고, pair마다 position에 따라 돌려서, 내적에 상대 위치가 들어가게 만드는 방법**이다. Attention 경로에서 볼 때는 **QKV projection 후에, Attention 계산 전에** 들어간다.

![RoPE가 QKV projection 후에 Q/K만 회전시키는 경로](assets/attention-03-rope-insertion.svg)

전체 흐름은 다음 세 단계다.

| 단계 | 하는 일 | 왜 필요한가 |
|---|---|---|
| ① 2D pair로 보기 | Q와 K를 dimension 두 개씩 묶어 2D 평면의 점으로 본다 | 각 pair를 독립적으로 회전시킬 수 있다 |
| ② pair마다 다르게 회전 | pair $i$는 position 한 칸당 $\theta_i$만큼 돌린다 | position을 angle로 넣는다 |
| ③ Q′·K′ 내적 | 회전된 Q와 K를 내적한다 | 회전량 차이 $(m-n)\theta_i$가 score에 들어간다 |

![RoPE overview: Q/K를 2D pair로 보고 position만큼 회전한 뒤 내적한다](assets/attention-03-rope-overview.svg)

여기서 **query position을 $m$, key position을 $n$**이라고 쓴다. 한 token의 $x_t,q_t,k_t,v_t$는 모두 같은 position $t$이고, $m,n$은 attention에서 **query token과 key token을 짝지을 때** 쓰는 position이다. **같은 token을 볼 때는 $m=n=t$**, 다른 token을 볼 때는 $m\ne n$이다.

### 2.1 Q와 K를 2D pair로 본다

$d_k$는 **한 head의 Q/K dimension**이다. RoPE는 인접한 dimension 두 개씩을 pair로 본다. 즉 $q^{(i)}=(q_{2i},q_{2i+1})$이고, K도 같은 방식으로 pair를 만든다. 이건 값을 바꾸는 게 아니라, **각 column이 하나의 pair인 $2\times(d_k/2)$ view로 해석하는 것**이다.

예를 들어:

$$q=[1,0,0,1]
\quad\longrightarrow\quad
\text{pair 0}=(1,0),\ \text{pair 1}=(0,1)$$

### 2.2 pair마다 조금씩 다르게 회전한다

$i$번째 pair는 position 한 칸당 $\theta_i$ radian만큼 돌아가므로, position $m$에서는 **$m\theta_i$만큼 회전**한다. (여기서 $\theta_i=10000^{-2i/d_k}$이고, §1의 frequency scaling base $10000$을 사용한다.)

회전은 **vector 길이는 그대로 두고 방향만 바꾼다.** pair마다 $\theta_i$가 달라서, 같은 position에서도 서로 다른 스케일의 position 신호를 만든다. 빠른 pair와 느린 pair가 있지만, **둘 다 주기적이라 한 pair가 near/far를 전담하는 것은 아니다.**

2D pair $(x,y)$를 각도 $\phi$만큼 돌리는 공식은 다음과 같다:

$$(x,y)\;\longrightarrow\;(x\cos\phi-y\sin\phi,\;x\sin\phi+y\cos\phi)$$

§2.1의 예시에 $m=20$을 적용하면:

| pair | 원래 점 | $\theta_i$ | $m=20$에서 회전 | 회전한 점 |
|---|---|---:|---:|---|
| 0 | $(1,0)$ | 1 | $20$ rad | $(0.408,0.913)$ |
| 1 | $(0,1)$ | 0.01 | $0.2$ rad | $(-0.199,0.980)$ |

### 2.3 Q′와 K′를 내적하면 상대 위치가 나타난다

$i$번째 pair의 회전을 2D rotation matrix $R$로 쓰면:

$$q_m^{(i)\prime}=R(m\theta_i)q_m^{(i)},\qquad k_n^{(i)\prime}=R(n\theta_i)k_n^{(i)}$$

$\Delta=m-n$이라고 하면, 회전 행렬의 transpose는 inverse rotation이므로 $R(m\theta_i)^T R(n\theta_i)=R(-\Delta\theta_i)$다. 따라서:

$$(q_m^{(i)})^T R(m\theta_i)^T R(n\theta_i)k_n^{(i)}
=(q_m^{(i)})^T R(-\Delta\theta_i)k_n^{(i)}$$

즉 **QK product의 position 효과는 절대 위치 $m,n$이 아니라 상대 위치 $\Delta=m-n$으로 들어간다.** 실제 score는 content $q,k$에도 depend하며, pair별 기여를 모두 합친 뒤 $1/\sqrt{d_k}$를 곱한다.

§2.1의 예시에서는 **$q^{(i)}=k^{(i)}$인 aligned unit vector**로 둔다. 그러면 각 pair의 dot product가 $\cos(\Delta\theta_i)$가 된다. $m=20,n=18$이면 $\Delta=2$이므로:

| pair | $\Delta\theta_i$ | dot product |
|---|---:|---:|
| 0 | 2 | $\cos2\approx-0.416$ |
| 1 | 0.02 | $\cos0.02\approx0.9998$ |

![RoPE의 Q/K 회전과 상대 위치](assets/attention-03-rope.svg)

### 2.4 왜 더하기 대신 회전인가

**Q/K에만 position을 넣는 이유는 attention score가 Q/K로 계산되기 때문**이다. V는 score를 만들지 않고, softmax weight로 content를 섞는 값이다. 그래서 RoPE는 V를 회전하지 않는다.

**embedding에 더하기와 Q/K에 더하기는 linear projection 덕분에 연결된다.** $(x_t+p_t)W_q=x_tW_q+p_tW_q$이므로, embedding에 더한 뒤 projection하는 것은 projection 후에 projected position을 더하는 것과 같다. 차이는 embedding에 더하면 **V와 token representation 전체에도 position이 들어간다**는 점이다.

| 측면 | Q/K에 더하기 | Q/K에 회전 |
|---|---|---|
| Position 효과 | content-position cross term이 함께 들어감 | 상대 위치 $\Delta$로 묶여 들어감 |
| Q/K norm | position vector에 따라 바뀔 수 있음 | 보존 |
| V | embedding에 더하면 position을 상속함 | 회전하지 않음 |

다만 **additive sinusoidal PE도 $p_m^{(i)}\cdot p_n^{(i)}$ 형태로 상대 위치 정보를 가질 수는 있다.** RoPE의 차이는 additive 방식의 content-position cross term 없이, **회전된 QK product의 position 효과가 상대 위치로 직접 들어간다**는 점이다.

## 3. 학습한 범위를 넘으면 무슨 일이 생기는가

기본적으로 모델은 **학습한 position과 회전량 분포**에 맞춰 동작한다. 4K로 학습했다면, 모델은 그 범위에서의 position과 $\Delta\theta_i$에 익숙하다. 그 이상의 길이로 추론하려면, **새로운 position/relative-position regime을 어떻게 다룰지가 문제**다.

### 3.1 길이가 늘면 절대 위치와 상대 거리가 함께 늘어난다

§2에서 본 것처럼, QK product에는 $\Delta\theta_i$가 들어간다. 따라서 **long context에서 $\Delta$가 커지면, score에 들어가는 회전량 $\Delta\theta_i$도 학습 범위를 벗어나 커진다.** 4K 길이로 학습한 모델은 대체로 **4K 이하의 position과 상대 거리 $\lvert m-n\rvert$에서 형성된 attention score 분포**를 경험했다. 32K로 늘리면 두 가지가 함께 벗어난다.

- **절대 위치 문제**: 길이가 늘면서 $m,n$ 자체가 학습 범위를 벗어난다. 그 position에서 회전한 Q/K는 처음 보는 값이므로, 모델이 그 회전을 어떻게 사용해야 할지 보장할 수 없다.
- **상대 위치 문제**: 길이가 늘면서 더 큰 $\Delta=m-n$도 생긴다. 그 상대 거리에서의 QK score도 학습 때와 다른 분포가 될 수 있다.

예를 들어 $m=30000,n=29999$이면 $\Delta=1$은 익숙하지만 **절대 위치는 처음**이고, $m=30000,n=2000$이면 **절대 위치와 $\Delta=28000$이 둘 다 처음**이다.

![학습 4K와 평가 32K에서 상대 거리가 달라지는 모습](assets/attention-03-long-context-regime.svg)

### 3.2 그래서 score 분포가 달라질 수 있다

**이 문제는 RoPE에만 있는 것은 아니다.** Sinusoidal PE도 새로운 position에 대해 같은 종류의 일반화 문제를 갖는다. RoPE에서는 QK product에 $\Delta=m-n$이 명시적으로 들어가기 때문에, **일반적인 position extrapolation 문제가 relative-position regime으로 드러나기 쉽다.**

§2의 QK product에도 $\Delta=m-n$이 들어간다. 따라서 $\Delta$가 학습 범위를 벗어나면, **모델이 그 상대 거리에서 score를 어떻게 해석해야 할지 보장할 수 없다.** 즉 문제는 단순히 “본 적 없는 각도”가 아니라, **학습하지 못한 position/relative-position regime에서 attention score 분포가 달라지는 것**이다. 이런 변화가 perplexity 폭발로 나타날 수 있다.

§4의 PI/NTK/YaRN은 이 regime을 학습한 범위에 가깝게 조정하는 방법들이다.

## 4. 그래서 어떻게 확장할 것인가 — position/frequency scaling과 long-context training

이 문제를 해결하는 방법은 크게 **position/frequency를 조정하는 scaling**과 **long-context 데이터로 추가 학습하는 방법**이 있다.

길이를 늘리는 방법은 두 가지로 나눌 수 있다. **PI는 position scaling**, **NTK/YaRN은 frequency scaling**이다.

**PI는 position 자체를 $m/s$로 줄여서, 새로운 $\Delta$를 다시 학습한 regime 쪽으로 압축한다.**

![Position Interpolation으로 position을 학습 범위로 압축하는 모습](assets/attention-03-position-interpolation.svg)

**NTK/YaRN은 position을 줄이는 대신, pair별 회전 속도 $\theta_i$를 줄인다.** 고주파는 거의 유지하고, 저주파 pair는 더 느리게 해서 period를 늘린다.

![NTK와 YaRN의 frequency scaling](assets/attention-03-frequency-scaling.svg)

| 방법 | 아이디어 | 비용 |
|---|---|---|
| Position Interpolation (PI) | 위치를 선형 축소 $m \to m/s$ ($s>1$ = position scaling factor) — 본 각도 범위 안으로 압축 | fine-tuning 약간 필요, 고주파 해상도 손실 |
| NTK-aware scaling | base(10000)를 키워 주파수 전체를 재조정 — 고주파는 거의 유지, 저주파 pair의 회전을 더 느리게 해 period를 늘림 | zero-shot 가능하지만 한계 |
| **YaRN** | NTK + PI의 조합을 주파수 대역별로 다르게 적용 + attention temperature 보정 | 논문 보고: 이전 방법 대비 토큰 10×·학습 스텝 2.5× 절감 |

공통점: **"모델이 아는 각도"를 유지하면서 더 많은 위치를 담는다**. 다만 **PI와 NTK/YaRN 모두 RoPE 설정 변경으로 이루어진다.** PI는 position mapping $m\to m/s$를 바꾸고, NTK/YaRN은 frequency scaling으로 $\theta_i$를 조정한다. scaling은 base context가 짧은 모델을 위한 extension 옵션이고, 실제로는 long-context 데이터로 추가 학습하는 경우가 많다. YaRN 논문은 LLaMA를 원래 pretraining이 허용하지 않던 길이까지 extrapolation 가능하게 했다고 보고.

## 6. 이번 편에서 챙길 것

1. Attention은 순서를 모른다 → 위치를 넣어야 한다.
2. RoPE = Q,K를 위치 비례 각도로 회전. 내적의 position 효과는 상대 위치(m−n)로 들어간다. score는 content에도 depend한다.
3. Long context 붕괴는 학습하지 못한 position/relative-position regime에서 attention score 분포가 달라지는 문제.
4. PI/NTK/YaRN = 각도 스케일을 다시 맞추는 방법들.
5. KV cache에는 회전된 K가 들어간다 — 위치·RoPE 설정과 캐시는 항상 세트. RoPE config가 cache identity에 포함되어 있으면, 설정 변경 시 기존 cache는 miss가 되어야 한다.

**다음 편**: [#4 FlashAttention](2026-10-26-attention-04-flashattention.html) — 정확한 attention인데 왜 더 빠른가 (HBM↔SRAM, online softmax).

## 참고 자료 (References)

- Su et al., [*RoFormer: Rotary Position Embedding (RoPE)*](https://arxiv.org/abs/2104.09864) (2021) — 회전 행렬로 절대 위치를 넣고 self-attention에 상대 위치 의존을 심는 원문.
- Peng et al., [*YaRN: Efficient Context Window Extension of Large Language Models*](https://arxiv.org/abs/2309.00071) (2023) — RoPE가 학습 길이를 넘어 일반화하지 못한다는 문제의식과 해결.
- Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) — sinusoidal PE 그림 출처.
