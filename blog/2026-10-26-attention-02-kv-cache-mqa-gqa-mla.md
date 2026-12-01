---
layout: default
title: "Attention #2 — KV cache를 줄이는 세 가지 방법: MQA, GQA, MLA"
nav: blog
---

# Attention #2: KV cache를 줄이는 세 가지 방법 — MQA, GQA, MLA

1편에서 본 K/V 저장 구조를 바이트로 계산하면 layer 수, KV head 수, head 차원, dtype에 비례해 커진다.
이번 편은 "그래서 어떻게 줄이는가" — **KV head 수를 줄이는 길** (MQA/GQA)과 **KV 자체를 압축하는 길(MLA)**.
4-bit KV quantization 같은 양자화가 bytes/elem을 줄인다면, 이 세 기법은 공식의 다른 곱셈 인자를 줄인다.

## 0. KV cache가 뭔가 — 기본 정의부터

**KV cache = 각 layer에서 과거 token들의 K(key), V(value) vector를 저장해 둔 것.**

- attention은 현재 token의 Q와 과거 token들의 K로 유사도를 계산하고, V를 weighted sum한다. 이때 과거 token의 K/V가 매번 필요한데, **다시 계산하지 않고 저장해 두고 읽는다** — 이것이 KV cache다 (causal mask 덕분에 과거 K/V는 불변).
- 저장 단위는 **layer마다, token마다** 존재한다. 그래서 context가 길어질수록 cache는 선형으로 커진다.
- decode에서는 새 token 1개의 K/V를 cache에 append하고, 과거 전체 K/V를 읽어 attention한다.

![Attention #1의 계산 그림에 KV cache를 얹으면 — q3만 새로 계산하고 K/V는 cache에서 읽는다](assets/attention-02-attention-with-cache.svg)

그림처럼 **cache에는 과거 token들의 K/V activation matrix가 쌓인다.** $z$나 logits을 저장하는 게 아니라, attention에 쓰는 K/V다. causal mask 덕분에 과거 K/V는 불변이라, 다음 token에서는 새 K/V만 append하면 된다.

위는 **한 layer 내부**의 attention이고, 아래는 같은 일을 **N layer로 확장**한 그림이다.

![KV cache는 과거 token의 전체 layer forward를 아낀다](assets/attention-02-kv-cache-layers.svg)

여기서 중요한 점: **layer $\ell$의 K/V는 그 앞 layer들의 attention/FFN 결과를 projection한 값**이다. 그래서 K/V를 cache한다는 건 projection만 아끼는 게 아니라, **과거 token의 전체 layer forward를 다시 하지 않는 것**이다. 새 token만 전체 layer를 통과하고, 과거 token은 각 layer에서 K/V를 읽기만 한다.

이 편의 주제는 그 cache가 **너무 커서(HBM에 다 안 들어가고, 읽는 비용이 크다)** 어떻게 줄이는가다. #1에 기본 개념이 더 있고, 여기서는 줄이는 방법(MQA/GQA/MLA)을 본다.

물리적인 저장·이동은 다른 페이지에 맡긴다: **HBM/SMEM/register 계층과 tile 이동**은 [Serving #2](#), **attention kernel의 Q/K/V tile 처리**는 [Attention #4](#), **paged layout과 decode 중 read/append 경로**는 [Serving #9](#)에서 다룬다.

## 1. Serving에서 KV cache가 하는 역할

크기 얘기 전에, 이 cache가 실제로 어떤 일을 하는지부터:

- **Decode 가속**: 과거 K/V를 재계산하지 않고 읽어서, 매 스텝 "읽기 + append"로 생성한다.
- **Prefix 재사용 (cache hit)**: 같은 prefix(시스템 프롬프트, 공유 문서)를 다른 요청이 쓸 때 재계산 없이 재사용 → TTFT 절감.
- **Capacity 결정**: HBM의 상당 부분을 차지하므로, 동시에 처리할 수 있는 요청 수와 mem-fraction의 핵심 변수가 된다.
- **Lifecycle 관리**: 요청 종료 시 회수, 오래 안 쓰이면 evict, 부족하면 L2 host DRAM/L3 external backend로 offload 후 복원. retraction(부족 시 쫓아내고 재개)도 이 관리의 일부다.
- **분산 배치·전이**: TP rank별 KV shard, prefill/decode disaggregation에서 prefill → decode worker로 KV handoff. 자세한 배치와 복제 예외는 [Serving #9](#)에서 다룬다.

## 2. KV cache 크기 — 숫자로 감 잡기

토큰당 KV cache 바이트를 $k_{\text{tok}}$라 하면:

$$k_{\text{tok}} = 2 \times n_{\text{layers}} \times n_{\text{heads}} \times d_{\text{head}} \times \text{bytes/elem}$$

여기서 $k_{\text{tok}}$는 token 1개를 저장하는 KV bytes이고, $n_{\text{layers}}$, $n_{\text{heads}}$, $d_{\text{head}}=d_k$, bytes/elem은 각각 layer 수, KV head 수, head 차원, element당 byte 수다.

맨 앞의 $2$는 **K와 V 두 벡터를 각각 저장**하기 때문이다 (K 하나, V 하나).

아래 그림은 **Llama-3.1-8B의 실제 [config](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B/blob/main/config.json)**를 예시로 푼 것이다 — 32 layers · 8 KV heads · head_dim 128 · bf16이며, max_position_embeddings=131072라 100K token 예시도 context 범위 안이다. **막대 하나가 head 하나의 1×128 vector이고, 그걸 layer 수만큼 쌓는다.** token 수가 늘면 그 스택이 선형으로 커진다.

![token 1개의 KV cache = (K+V) × layers × heads × d_head × dtype](assets/attention-02-kv-cache-size.svg)

큰 모델의 decode에서는 매 스텝 **model weight와 request의 KV history**를 읽는다. 개념적으로 step당 HBM traffic은 다음처럼 나눌 수 있다.

$$M_{\text{step}} \approx W_{\text{step}} + \sum_{i=1}^{B} L_i k_{\text{tok}}$$

여기서 $W_{\text{step}}$는 step에서 읽는 weight bytes, $B$는 active request 수, $L_i$는 request $i$의 context 길이다. **Weight는 batch가 공유하지만, KV는 request별 $L_i$에 비례해 쌓인다.** 그래서 batch와 context가 커지면 KV가 capacity와 bandwidth의 더 큰 항목이 될 수 있다. 이 정량 분석(capacity와 step당 traffic, weight:KV 비율)은 [Serving #3](#)에서 실제 모델 예시로 다룬다. 방법론의 원전은 [kipply의 Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/).

최적화 기법들은 결국 이 공식의 변수 하나씩을 줄이는 싸움. 이 편에서는 그중 **attention 구조 변형(MQA/GQA/MLA)만 다룬다** — head 수와 latent 차원을 바꾸는 방법들이다. 나머지 인자들은 별도 페이지로:

| 인자 | 줄이는 기법 | 어디서 다루나 |
|---|---|---|
| $n_{\text{heads}}$(KV) | MQA / GQA | 이 편 §3 |
| $n_{\text{heads}} \times d_{\text{head}}$ → latent 차원 | MLA | 이 편 §4 (+ #5 심화) |
| bytes/elem (dtype) | weights/KV/activation 양자화 | [Serving #10](#) |
| GPU에 안 들어가는 캐시 | HiCache L2/L3 (host DRAM / external backend) | [Serving #7](#) |

## 3. MQA / GQA — KV head를 공유시킨다

공식의 첫 번째 인자 $n_{\text{heads}}$(KV)부터 보자. MHA에서는 Q head마다 자기 K/V head가 있다. MQA/GQA는 **Q는 그대로 두고 K/V만 여러 Q head가 공유**한다:

![MHA vs GQA vs MQA — KV head 공유 구조](assets/attention-02-mha-gqa-mqa.svg)

| 방식 | KV head 수 | 캐시 크기 | 특징 |
|---|---|---|---|
| MHA | = Q head 수 ($h$) | 기준 | 품질 기준점 |
| GQA | $h/g$ (g개씩 묶음) | $1/g$ | MHA급 품질, MQA급 속도 |
| MQA | 1 | $1/h$ | 가장 빠르지만 품질 하락 가능 |

**공유가 계산에 미치는 영향**: Q head는 여전히 $h$개 전부 존재하고, 각 Q head는 자기 query로 attention을 따로 수행한다. 다만 **한 그룹의 Q head들이 같은 K/V를 읽는다** — 예: GQA-8이면 Q 8개가 KV 1개를 공유한다. 즉 query의 다양성은 그대로지만, 참조하는 key/value의 다양성은 줄어든다.

**왜 품질이 크게 안 떨어지나**: attention 출력은 Q별로 다른 가중치로 V를 섞기 때문에, K/V를 공유해도 Q가 다르면 다른 정보를 꺼내게 된다. MQA(KV=1)는 이 공유가 극단적이라 표현력이 떨어지는 경우가 있고, GQA는 그룹을 작게(2~8) 유지해 MHA에 가까운 품질을 지킨다.

![MHA vs GQA — Q별 출력 z는 생성하되, 저장 KV는 4개에서 2개로 축소](assets/attention-02-gqa-sharing-compute.svg)

- GQA 논문(Ainslie et al., 2023): **uptrained GQA는 MHA에 가까운 품질, MQA에 가까운 속도**. 기존 MHA checkpoint를 원 pretrain의 5% compute로 GQA에 맞게 uptrain하는 레시피도 제시한다.
- 실제 채택: LLaMA-2-70B(64 Q / **8 KV heads**, GQA-8)는 MHA 대비 **KV cache를 1/8로 축소**했다. Mistral, Qwen 등 최신 모델도 대부분 GQA를 쓴다.
- 최신 frontier 예: **Qwen3.5-397B-A17B**의 [config](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json)는 full_attention layer에서 **32 Q / 2 KV heads · head_dim 256**, 즉 **GQA-16**이다. 다만 60 layer 중 4번째마다만 full_attention이고 나머지는 linear_attention인 hybrid라, 전체 cache/state 크기를 60-layer GQA 공식으로 단순 계산하면 안 된다.
- 시스템 연결: config.json의 `num_key_value_heads`가 바로 이 숫자. 서빙 시 KV pool 크기 계산·양자화 대상 크기가 이 값으로 결정된다. Hybrid 모델은 `layer_types`도 함께 봐야 한다.

## 4. MLA — head를 줄이는 대신, KV를 압축한다

GQA도 결국 KV head × $d_{\text{head}}$를 저장한다. DeepSeek의 **MLA**(Multi-head Latent Attention)는 발상을 바꿨다:

> **K/V 전체를 저장하지 말고, K/V를 만들어낼 수 있는 저차원 latent $c_t^{KV}$를 저장하자.** 여기서 $t$는 token position이다.

기존 방식과 나란히 보면 차이가 분명하다. 기존에는 $x$를 K/V로 projection해서 저장하지만, MLA는 **$x$를 먼저 작은 latent $c$로 압축해서 저장**한다.

![기존 K/V cache와 MLA latent cache — latent를 cache하고 필요하면 K/V를 복원하는 구조](assets/attention-02-mla-latent.svg)

MLA의 기본 구조는 **latent를 cache하고, 필요하면 K/V를 복원하는 것**이다. 그림에서 두 projection의 의미는 다음과 같다.

1. **Down-projection — 큰 $x$를 작은 $c$로 압축**
   - $c_t^{KV} = W^{DKV} x_t$
   - $W^{DKV}$는 hidden state를 저차원 latent로 바꾸는 learned matrix다. **cache의 핵심 대상은 이 $c_t^{KV}$다.**
2. **Up-projection — 작은 $c$에서 K/V를 복원**
   - $k_t = W^{UK} c_t^{KV}$, $v_t = W^{UV} c_t^{KV}$
   - $W^{UK}, W^{UV}$는 latent에서 head별 K/V를 만들 수 있는 learned matrix다. 여기서 “up”은 **작은 latent에서 다시 큰 K/V 표현으로 돌아가는 것**을 뜻한다.

단순 계산으로 보면, full K/V가 $2\times8192=16384$ elements일 때 latent가 512 elements라면 $512/16384=1/32$다. 즉 **같은 layer·token 기준으로 저장량이 1/32가 된다.** 실제 RoPE key와 모델별 cache payload·정확한 비율은 #5에서 다룬다.

**심화 링크**: [Attention #5](#)에서 down/up projection, matrix absorption, decoupled RoPE와 실제 KV pool payload를 다시 자세히 본다. 이 편에서는 아래 비교 표처럼 **MQA/GQA와 다른 축의 압축**이라는 큰 그림만 잡으면 된다.

요약 비유: GQA는 여러 Q가 같은 KV를 공유해 아끼고, MLA는 압축된 latent 표현으로 연산해 cache entry를 줄인다.

## 5. 세 방법을 KV cache 공식으로 다시 보기

| 기법 | 줄이는 것 | 작동 원리 |
|---|---|---|
| MQA/GQA | $n_{\text{heads}}$(KV) | head 공유 |
| MLA | $n_{\text{heads}} \times d_{\text{head}}$ 전체 → latent 차원 | 행렬 분해(저차원 근사) |
| 4-bit KV quantization/FP8 (양자화) | bytes/elem | 저장 정밀도 |
| HiCache L2/L3 | GPU에 올릴 양 (오프로딩) | 메모리 계층 |

서로 직교라 **조합 가능**하다. 예를 들어 DSV4-Flash의 MLA에 4-bit KV quantization을 적용한 **별도 runtime port**도 있다 ([Serving #10](#)). 이는 stock checkpoint의 기본 KV dtype이 아니라 port에서의 적용 사례다. latent $c_t^{KV}$를 양자화하면 압축률이 곱해진다.

> 양자화·오프로딩(L2/L3)은 attention 구조가 아니라 **저장/계층 영역**이라 여기서는 다루지 않는다. Quantization은 **[Serving #10](#)**, 오프로딩은 [Serving #7](#)에서.

## 6. 이번 편에서 챙길 것

1. decode는 가중치 공유가 돼도 KV는 요청별이라, 배치가 크면 KV가 지배 항목.
2. MQA/GQA = KV head 공유. `num_key_value_heads`가 그 숫자. GQA = 품질/속도 중간점.
3. MLA = full K/V 대신 latent $c_t^{KV}$를 cache한다. 실제 inference에서 full K/V 복원을 피하는 absorption 최적화는 #5에서 다룬다.
4. GQA/MLA/양자화/오프로딩은 서로 다른 인자를 줄이므로 조합된다.

**다음 편**: [Attention #3](#) — RoPE가 뭘 회전시키는지, 그리고 왜 long context가 어려운지.

## 참고 자료 (References)

- Ainslie et al., [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245) (2023) — MQA의 품질 문제와 GQA의 절충, uptraining 레시피(원 pretrain의 5% compute).
- DeepSeek-AI, [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434) (2024) — MLA 원문.
- kipply, [*Transformer Inference Arithmetic*](https://kipp.ly/transformer-inference-arithmetic/) — KV cache가 capacity와 latency에 미치는 영향을 숫자로 전개. 서빙 엔지니어 필독.
