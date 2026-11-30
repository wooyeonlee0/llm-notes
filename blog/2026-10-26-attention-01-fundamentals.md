---
layout: default
title: "Attention 기초 — 시스템 전문가를 위한 Q/K/V부터 prefill/decode까지"
nav: blog
---

# Attention #1: 기초 — Q/K/V부터 prefill/decode까지

TTFT, TPOT, KV cache OOM처럼 매일 튜닝하는 지표들이 모델 내부의 어떤 연산에서 나오는 걸까?
이 시리즈는 수식을 최소로 걷어내고, 시스템 엔지니어의 언어로 Attention을 열어본다. 1편은 "이미 아는 것(TTFT, TPOT, KV cache)이 모델 내부의 무엇과 연결되는지"의 정리.

**먼저 전체 그림.** 한 layer 안의 attention module은 이렇게 생겼다 — $x$를 Q/K/V로 바꾸고, attention 계산을 하고, $W_o$로 출력한다. 아래에서 이 box를 하나씩 열어본다.

![Attention module 내부: qkv projection → attention 계산 → Wo 출력](assets/attention-01-attention-box.svg)

※ **single-token(한 토큰)**로 단순화한 그림이다. 실제 attention module은 $L$(sequence length)개 토큰에 대해 동작하고, decode는 그 중 query가 1개인 특수 케이스다.

**전체 의미**: 이 글에서 다루는 **decoder-only causal self-attention**은 **한 토큰의 의미를, 과거 토큰들의 정보로 보강하는 과정**이다. "지금 토큰이 과거 토큰들 중 무엇을 얼마나 참고할지"를 정해서 그 정보를 섞는다. 여기서 **$x$는 그 토큰의 현재 이해/맥락 상태(입력 hidden state)**이고, **attn_out은 과거 맥락까지 반영돼 풍부해진 이해 상태(module 출력)**다. 토큰 자체가 바뀌는 게 아니라 **같은 토큰의 표현이 업데이트되는 것**이 핵심이다.

각 단계의 의미:

- **qkv projection**: 같은 $x$를 세 가지 시각으로 바꾼다 — 찾고 싶은 것(q), 담고 있는 것(k), 전달할 내용(v). (module 이름은 QKV projection이라 부르지만, single-token 값은 $q,k,v$로 쓴다.)
- **Attention 계산**: q와 k로 "누가 관련 있는지" 점수를 매기고, softmax로 비율을 만든 뒤 그 비율로 v를 섞는다. Decoder는 미래 토큰을 mask해서 과거만 본다(§6).
- **$W_o$ 출력**: 섞인 결과($z$)를 다시 모델의 표현 공간으로 돌려놓는다. module의 최종 출력을 **attn_out**이라 부른다.

이제 이 box를 하나씩 연다.

## 1. Attention이 하는 일, 한 문장으로

**Attention은 $Q,K,V$로 관련도를 재고 value를 섞는 연산/모듈이고, Transformer는 그걸 FFN·residual·LayerNorm과 함께 쌓은 아키텍처다.** 어떤 token을 볼 수 있는지는 attention 자체보다 **mask와 wiring**이 정한다. 원조 Transformer는 encoder–decoder라서 encoder self-attention은 bidirectional(모든 token을 봄)이고, decoder self-attention은 causal(과거만 봄)이다. **이 글에서는 이하 attention을 decoder-only causal self-attention의 뜻으로 쓴다.**

**Decoder-only causal self-attention은 각 토큰이 다음을 예측할 때 "이전 토큰 중 누구를 얼마나 볼지"를 내용(벡터) 기반으로 동적으로 결정하는 연산.**

- 이전 방식(RNN)은 과거를 고정 크기 state 하나에 압축 → 정보 손실.
- Causal decoder serving에서는 지금까지의 K/V를 cache에 보관하고 읽는다. **품질을 얻은 대신 'KV cache 메모리'와 '대역폭 병목'이라는 빚을 남겼다.** 이 트레이드오프가 1편의 핵심.

## 2. QKV projection — $x$를 $q,k,v$로

토큰마다 q, k, v 세 벡터를 만든다. 먼저 각 벡터의 역할부터 보자. **소문자(q,k,v,z)는 한 토큰의 vector, 대문자(Q,K,V,Z)는 전체 token을 쌓은 matrix로 쓴다.**

| 벡터 | 역할 | 비유 |
|---|---|---|
| **q** (query) | "나는 지금 이런 정보를 찾고 있다" | 검색어 |
| **k** (key) | "나는 이런 정보를 담고 있다" (광고) | 각 항목의 색인 |
| **v** (value) | "나를 선택하면 이 내용을 준다" | 각 항목의 실제 내용 |

이 세 벡터는 현재 token 표현 $x$에 학습된 변환 행렬 $W_q,W_k,W_v$를 곱해 만든다. **single-token으로 한 토큰만 보고 있지만, projection은 row마다 독립이라 실제로는 $X$ 전체에 같은 곱셈을 적용한다.** Q/K/V **생성 계산**과 layer/head별 차이는 §4–5에서 본다.

![x가 Wq, Wk, Wv로 projection되어 q, k, v가 된다](assets/attention-01-x-to-qkv.svg)

수식으로는:

$$q = xW_q,\qquad k = xW_k,\qquad v = xW_v$$

- **projection이란**: 단순한 **선형 변환(행렬 곱)**이다. 같은 $x$를 세 개의 다른 기준으로 읽는 것이라 보면 된다.
- **왜 세 행렬이 따로 있나**: Q와 K는 **관련도를 비교하기 위한 공통 공간**으로, V는 **실제 내용을 전달하기 위한 공간**으로 각각 다른 표현으로 보낸다. 역할이 다르니 변환도 다르게 학습된다.
- **차원**: $x$는 $d_{\text{model}}$이고, head 하나의 $q,k,v$는 $d_{\text{head}}$로 줄어든다. 전체 차원 정리는 §5 표에 있다.
- **$W_q,W_k,W_v$는 학습된 고정 가중치**다. 서빙 중엔 바뀌지 않고, $x$가 달라질 때마다 그 행렬로 곱셈만 새로 한다 (§4에서 자세히).

## 3. Attention 계산 — 한 head에서

projection으로 만든 $q,k,v$를 실제로 어떻게 쓰는지 보자. 핵심은 **query와 key로 관련도를 재고, 그 비율로 value를 섞는 것**이다. 먼저 **한 토큰의 query $q$**가 과거 토큰들과 무엇을 하는지 보고, 그 뒤에 이걸 $L$개 출력으로 확장한 matrix 형태를 본다. (그림에서 $L$은 **sequence length = 토큰 개수**다.)

![한 토큰의 query q가 자기 자신을 포함한 과거 L개 K/V와 계산: q(1×d_k)·Kᵀ(d_k×L) → s(1×L) → softmax(α) → z(1×d_k)](assets/attention-01-single-token-attention.svg)

**single-token — 한 토큰 출력의 계산 순서:**

1. **Similarity (score)**: 현재 토큰의 $q$와 과거 각 토큰의 $k_j$를 내적 → $s_j = q \cdot k_j / \sqrt{d_k}$ ($j=1..L$). 여기서 $d_k$ (= $d_{\text{head}}$)는 per-head key dimension이다.
2. **Normalize (softmax)**: $\text{softmax}(s_1, \dots, s_L)$ → 합이 1인 가중치 $\alpha_j$ (과거 토큰 $j$를 얼마나 볼지). **Decoder에서는 이 직전에 causal mask를 적용한다(§6).**
3. **Weighted sum**: $z = \sum_j \alpha_j v_j$ → 선택된 과거 토큰들의 V를 섞어서 head 하나의 weighted-sum output $z$를 만든다 ($\alpha_j$ = $j$번째 과거 토큰의 attention weight, 합=1)

Decode는 이 계산을 query 1개에 대해 하지만, 과거 $L$개 K/V 전체와 비교하므로 score는 $1 \times L$이다.

---

**batched matrix form — 이걸 $L$개 출력에 대해 동시에 하면 matrix가 된다.** 토큰별 $q_i,k_i,v_i$를 행으로 쌓아 $Q,K,V$ ($L \times d_k$)로 만들면, $QK^\top$은 $L \times L$이 된다. **행은 query, 열은 key**다. Prefill은 $L$개 query를 한 번에, decode는 query 1개만 계산한다(§6). query마다 미래를 가리는 causal mask는 §6에서 본다.

![Attention = softmax(QKᵀ/√d_k)·V의 차원 흐름: Q(L×d_k)·Kᵀ(d_k×L) → S(L×L) → softmax(α) → Z(L×d_k)](assets/attention-01-shape-flow.svg)

$$Z = \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

대문자 $Q,K,V,Z$는 여러 token을 모은 matrix이고, 소문자 $q_i,k_i,v_i,z_i$는 $i$번째 token의 vector다. $z_1$은 $Z$의 첫 행이다.

**왜 $\sqrt{d_k}$로 나누나**: $d_k$는 key 벡터의 차원(= head 하나의 차원, $d_{\text{head}}$)이다. 차원이 클수록 내적 분산도 커진다. 그대로 softmax에 넣으면 극단값으로 쏠려(saturation) gradient가 소실되므로, 점수 분산을 ~1로 맞추는 안전장치.

## 4. Weights vs activations — 무엇이 고정이고 무엇이 매번 계산되나

여기서 자주 헷갈리는 구분이 있다:

- **Weights ($W_q, W_k, W_v$)**: **학습이 끝난 뒤엔 고정된 숫자들**. 서빙 중엔 절대 안 바뀐다. GPU에 올려둔 채로 매번 같은 행렬을 읽기만 한다.
- **Activations ($x^{(l)}$, $q$, $k$, $v$, $z$)**: **입력마다 매번 새로 계산되는 중간 결과들**. 토큰마다 $x$가 다르니 $q$도 매번 새로 만든다.

즉 "$q$를 새로 만든다"는 건 가중치를 갱신한다는 게 아니라, **고정된 행렬과 새 입력으로 곱셈을 새로 한다**는 뜻이다. 가중치가 바뀌는 건 학습(backward+optimizer update)때뿐이고, 서빙은 forward만 반복한다.

그리고 $x^{(l)}$는 token의 **현재 표현(hidden state)**인데, layer를 지나며 attention·FFN update가 더해져 바뀐다. 이 $x$가 Q/K/V의 재료다. 각 layer $\ell$에서는 그 layer의 $W_q^{(\ell)}, W_k^{(\ell)}, W_v^{(\ell)}$로 Q/K/V를 만든다. **layer마다 다른 가중치라서 Q/K/V도 layer마다 다르다.** (최종 출력은 §7에서 본다.)

## 5. Multi-head, output projection, 차원 정리

하나의 큰 attention 대신, Q/K/V를 $h$개의 작은 head로 쪼개서 각각 attention한 뒤 합친다 (multi-head). 위의 attention box가 2-head에서는 이렇게 확장된다 — **head별 projection·계산이 병렬로 늘어나고, concat + $W_o$는 항상 하나**:

![Multi-head 확장: head별 QKV projection과 attention 계산이 병렬 2개, concat과 Wo는 1개](assets/attention-01-attention-box-2head.svg)

- head마다 다른 projection weights를 쓰므로 **서로 다른 관계**(문법적 의존, 지시어 해소, 위치 패턴 등)를 병렬로 학습할 수 있다.
- head별 $z$를 concat하면 $z_{\text{cat}}$이고, $W_o$는 그걸 **학습된 비율로 섞어(aggregate)** attn_out을 만든다. 단순히 나열하는 게 아니라 **head들의 발견을 하나로 조합**하는 단계다.
- 시스템 관점: head 수 $h$와 head 차원 $d_k$는 **KV cache 크기와 커널 병렬화 단위**를 결정하는 숫자. 2편에서 MQA/GQA가 KV head 수를, MLA가 head별 K/V 저장 자체를 어떻게 바꾸는지 다룬다.

여기까지 등장한 차원을 한곳에 모은다. $L$ = 토큰 수, $h$ = head 수, $d_k = d_{\text{head}}$ (head 하나의 차원), $d_{\text{model}} = h \times d_{\text{head}}$ (전체 model hidden size).

| 기호 | 의미 | 토큰 1개 (vector) | 전체 (matrix) |
|---|---|---|---|
| $x$ | hidden state | $d_{\text{model}}$ | $X$: $L \times d_{\text{model}}$ |
| $q,k,v$ | head별 표현 | $d_{\text{head}}$ | $Q,K,V$: $L \times d_{\text{head}}$ (head별) |
| $W_q,W_k,W_v$ | projection | — | $d_{\text{model}} \times d_{\text{head}}$ (head별) |
| $s$ | row score | $1 \times L$ | — |
| $S$ | score | — | $L \times L$ (head별) |
| $z$ | head별 weighted sum | $d_{\text{head}}$ | $Z$: $L \times d_{\text{head}}$ (head별) |
| $z_{\text{cat}}$ | head concat | $d_{\text{model}}$ | $Z_{\text{cat}}$: $L \times d_{\text{model}}$ |
| $W_o$ | output projection | — | $d_{\text{model}} \times d_{\text{model}}$ |
| attn_out | module 출력 | $d_{\text{model}}$ | $L \times d_{\text{model}}$ |

$QK^\top$이 $L \times L$인 이유도 여기 보인다: ($L \times d_{\text{head}}$) $\times$ ($d_{\text{head}} \times L$) = **모든 토큰 쌍의 점수**. 이 크기가 attention의 $O(L^2)$ 비용이다.

## 6. Causality와 serving — mask, KV cache, prefill/decode

### 6.1 Causal mask — "미래를 보지 마"

마스크가 필요한 이유는 **입력에 "미래 토큰이 이미 존재하는" 상황이 있기 때문**이다. 그 상황은 두 가지다:

- **학습**: 정답 문장 전체가 입력으로 들어온다. $i$번째 토큰이 $i+1$ 이후를 볼 수 있으면, 다음 토큰 예측이 아니라 정답을 그대로 읽는 반칙이 된다.
- **추론 Prefill**: 프롬프트 전체가 동시에 들어온다. $i$번째 토큰이 프롬프트의 $i+1$번째 토큰을 볼 수 있으므로, 여기서도 같은 규칙(과거에만 의존)을 강제해야 학습된 모델의 동작과 일치한다.

그래서 §3의 scaled score $S = QK^\top/\sqrt{d_k}$에서 **upper triangle ($j>i$, query보다 나중 token)**을 $-\infty$로 채워 softmax 결과가 0이 되게 한다. 즉 **현재 query가 미래 key를 보는 칸**을 막는다. 이것이 **causal(autoregressive) mask**.

| 상황 | 미래 토큰 존재? | causal mask 필요? |
|---|---|---|
| 학습 | O (정답 전체가 입력) | O (반칙 방지) |
| 추론 Prefill | O (프롬프트 전체가 동시에) | O (같은 규칙 유지) |
| Decode | X (아직 생성 안 됨) | 불필요 (자연 성립) |

![Attention 흐름과 causal mask의 하삼각 구조](assets/attention-01-qkv-causal.svg)

**Causal decoder 예시**: "Thinking"은 미래인 "Machines"를 볼 수 없으므로 $z_1 = v_1$이고, "Machines"는 과거 "Thinking"과 자기 자신을 봐서 $z_2 = 0.12v_1 + 0.88v_2$가 된다. (Alammar의 점수 숫자를 가져와, 우리가 causal decoder 규칙으로 다시 그린 예시다. 여기서 0.12와 0.88은 각각 $\alpha_{21},\alpha_{22}$다. 예시의 $x_i$는 첫 layer에서는 임베딩이고, 다른 layer에서는 그 layer의 입력 hidden state다.)

![Causal decoder 예시: Thinking은 self-only, Machines는 과거 Thinking과 자기 자신을 본다](assets/attention-01-causal-example.svg)

예시의 나눗수 8은 $\sqrt{d_k}=8$로 둔 값이다. 실제 decoder에서는 이 mask를 softmax 전에 적용한다.

### 6.2 KV cache — causal mask 덕분에 K/V는 불변

- 이 마스크 때문에 **토큰 $i$의 K/V는 이후 모든 토큰에서 그대로 재사용 가능**하다. 한 번 계산한 K/V가 시간이 지나도 변하지 않음.
- → **KV cache의 존재 이유**. 이 불변성이 없다면 토큰 1개 뽑을 때마다 이전 문장 전체의 K/V를 처음부터 다시 계산해야 한다.

### 6.3 Prefill vs decode — 같은 연산, 다른 병목

아래는 **충분히 큰 prefill GEMM과 작은 decode batch의 전형적인 조건**이다. 짧은 prefill이나 큰 decode batch, long-context KV traffic에서는 이후 Serving 시리즈에서 다룰 Roofline처럼 실제 **Arithmetic Intensity(AI)**와 hardware ridge를 비교해야 한다.

![prefill(한 번에, 큰 GEMM에서 compute) vs decode(1토큰씩, 작은 batch에서 bandwidth)](assets/attention-01-prefill-decode.svg)

| | Prefill | Decode |
|---|---|---|
| 입력 | 프롬프트 전체 (sequence length $L$) | 직전 토큰 1개 |
| Q shape (head 하나) | $L \times d_{\text{head}}$ | $1 \times d_{\text{head}}$ |
| K/V | 전부 새로 계산 → 캐시에 저장 | 캐시에서 읽기 + 새 1토큰 append |
| 연산량 | $O(L^2)$ attention (큰 matmul) | $O(L)$ (matmul 아닌 matvec) |
| 병목 | 충분히 큰 GEMM에서 **compute-bound** | 작은 batch에서 **memory-bandwidth-bound** |
| 서빙 지표 | TTFT | TPOT(ITL) |

최근 몇 년간(2022년 FlashAttention 전후부터)의 serving 최적화 연구가 나온 방향이 다 보인다:

- 큰 모델의 decode는 매 스텝마다 **model weight와 request의 KV history를 읽는다**. 작은 batch에서는 FLOPs보다 이 read가 latency를 지배하기 쉽다.
- 그래서 작은 batch의 decode는 **연산 속도(FLOPs)가 아니라 '메모리 읽기 감축' 싸움**이 되기 쉽다. 양자화(FP8 등), 배칭(가중치 읽기 공유), FlashAttention(중간 결과 materialization 감소)은 서로 다른 traffic를 줄인다.

## 7. 전체 흐름 — residual stream에 더한다

지금까지 attention 내부와 serving 단계를 봤다. 마지막으로 이 연산이 Transformer layer와 전체 모델의 어디에 놓이는지 한 단계 위에서 보자.

그중 한 layer 안에서는 이렇게 생겼다. **여기서 `Layer ℓ`은 아래 그림의 `Layer 1~N` 중 하나다.**

![Transformer layer의 residual stream과 Attention·FFN의 residual 연결](assets/attention-01-layer-flow.svg)

여기서 구분할 것이 둘이다. **흐르는 것은 데이터($x$)이고, 옆에서 일어나는 것은 연산(attention, FFN)이다.** 가중치($W_q$ 등)는 흐르지 않고, 연산 안에서 데이터를 변환하는 데 쓰인다.

여기서 **FFN은 position-wise MLP**다. Attention이 **token 사이에서 정보를 모으는** 역할이라면, FFN은 **각 token의 표현을 독립적으로 변환**하는 역할이다. $W_1$로 $d_{\text{model}} \to d_{\text{ff}}$로 넓히고, nonlinearity(GELU/SwiGLU)를 거쳐 $W_2$로 다시 $d_{\text{model}}$로 줄인다. **모든 token에 같은 FFN을 적용하지만, token끼리는 섞이지 않는다.** 그래서 역할이 갈라진다: attention = token 간 정보 교환, FFN = token별 feature 변환.

Attention과 FFN은 $x^{(l)}$를 통째로 대체하지 않고, **residual stream**(token별 hidden state)을 읽고 update를 **더하는** module이다. Attention은 head 결합 출력을 $W_o$로 projection한 뒤 stream에 더하고, FFN은 각 token에 독립적으로 적용되는 MLP의 출력을 다시 stream에 더한다. (LayerNorm은 흐름을 단순화하기 위해 생략.)

$$x_{\text{mid}} = x^{(l)} + \text{attn\_out}(x^{(l)}),\qquad x^{(l+1)} = x_{\text{mid}} + \operatorname{FFN}(x_{\text{mid}})$$

여기서 $x_{\text{mid}}$는 attention update를 더한 intermediate residual stream이다.


전체로 볼 때, token은 임베딩 $x^{(0)}$로 들어와서 $N$개의 layer를 지나며 hidden state가 갱신되고, 마지막 $x^{(N_{\text{layers}})}$에 lm_head를 곱해 **logits**(다음 token 후보 점수)가 된다. 아래 그림이 우리가 본 attention box가 layer와 모델에서 차지하는 자리 전체다:

![attention box → layer 내부(attention+FFN+residual) → N_layers번 적층 → lm_head → logits](assets/attention-01-layer-expansion.svg)

## 8. 이번 편에서 챙길 것

1. Attention = 내용 기반 동적 검색. Q=검색어, K=색인, V=내용.
2. $\sqrt{d_k}$ 스케일링은 softmax saturation 방지.
3. **Weights는 고정, activations은 매번 계산** — Q/K/V는 layer마다 다르다.
4. Causal mask 덕분에 K/V는 불변 → **KV cache 가능**.
5. **큰 prefill GEMM은 compute, 작은 decode batch는 bandwidth가 병목이 되기 쉽다.** 서빙 최적화의 많은 출발점이 이 비대칭에서 나온다.
6. KV cache의 역할·크기·줄이는 방법(MQA/GQA/MLA)은 다음 편에서 이어서 다룬다.

**다음 편**: MHA→MQA→GQA에서 KV head를 어떻게 공유하는가, 그리고 MLA가 왜 "KV cache를 행렬 분해로 압축"하는지.

## 참고 자료 (References)

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017) — 원 논문. "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely" — RNN을 버렸다는 선언이 곧 KV cache의 시작. §3.2만 읽어도 충분.
- Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) — 같은 내용을 그림으로. "it"이 "animal"을 가리키는 예시로 self-attention의 역할을 보여준다.
- Bahdanau et al., [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473) (2014) — attention weight를 $\alpha_{ij}$로, 출력을 $c_i = \sum_j \alpha_{ij} h_j$ ("weighted sum")로 쓴 원조 논문. 본문의 $\alpha$ 표기 출처.
- Dao et al., [*FlashAttention*](https://arxiv.org/abs/2205.14135) (2022) — 4편의 원문. "a missing principle is making attention algorithms IO-aware" — 정확히 1편 §6.3의 decode 병목을 attention 안으로 가져온 논문.
