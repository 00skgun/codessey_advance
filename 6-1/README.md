# A6-1 · NumPy로 만든 자동 미분 엔진

텐서가 계산 과정을 기억하게 하고, 손실에서 거꾸로 기울기를 전달했다. 계산이 맞는지 수치 미분으로 점검한 뒤 XOR과 MNIST를 학습시켰다.

## 실행 방법

Python 3.12에서 검증했다. 학습과 미분은 NumPy만 사용하고 그래프는 Matplotlib으로 그린다.

```powershell
python -m pip install -r requirements.txt
python gradient_check.py
python train.py
```

`data/`에 저장된 압축 파일을 우선 사용한다. 없으면 `mnist.py`가 [MNIST 미러와 파일 목록](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)에 있는 원본 4개를 내려받는다. SHA-256, IDX 헤더, 행·열 수를 확인한 뒤 픽셀을 255로 나눈다. 외부 데이터 로더는 쓰지 않는다.

## 01 · 계산 그래프의 역순으로 걷기

`tensor.py`의 Tensor는 값 `data`, 같은 크기의 기울기 `grad`, 부모와 미분 함수 `_backward`를 보관한다. 예를 들어 z=x×y에서 z 쪽 기울기가 g라면 x에는 g×y, y에는 g×x를 보낸다. 행렬 곱에서는 각각 G@Bᵀ, Aᵀ@G를 사용한다.

`autograd.py`의 `backward`는 먼저 부모부터 한 번씩 방문해 순서를 만든다. 그 순서를 거꾸로 따라가면 공유된 입력의 모든 경로에서 온 미분을 더한 뒤 다음 단계로 넘길 수 있다. 배치마다 복제된 편향의 기울기는 해당 축에서 합친다.

```python
from tensor import Tensor
from autograd import backward
x = Tensor([2., 3.])
loss = (x*x + x).sum()
backward(loss)
print(x.grad)  # [5. 7.]  두 경로의 2x와 한 경로의 1
```

## 02 · 층과 갱신 방법

`layer.py`는 Linear, ReLU, Sigmoid, Softmax를 제공한다. Linear는 `XW + b`를 계산하고, ReLU는 양수 입력의 미분만 통과시킨다. Sigmoid의 미분은 s(1−s)이다. Softmax의 각 성분은 서로 영향을 주므로 `p × (g − Σ(g × p))`를 사용한다.

```python
import numpy as np
from tensor import Tensor
from layer import Linear, ReLU, Sigmoid, Softmax, cross_entropy
from optimizer import SGD, Adam
x = Tensor([[1., 0.], [0., 1.]])
layer = Linear(2, 2, init="xavier")
opt = SGD(layer.parameters(), lr=0.01)
opt.zero_grad()
z = layer(x)
print(ReLU()(z).data, Sigmoid()(z).data, Softmax()(z).data)
cross_entropy(z, np.array([1, 0])).backward()
opt.step()
# 학습 스크립트에서는 두 Linear 층의 파라미터를 Adam에 함께 전달한다.
```

`optimizer.py`에서 SGD는 현재 기울기에 학습률을 곱해 뺀다. Adam은 기울기와 그 제곱의 이동평균을 각각 0.9와 0.999로 누적하고 초기 편향을 보정한다. 갱신 전에는 항상 잎 텐서의 기울기를 0으로 비운다.

초기화 옵션은 zero, random, he, xavier다. 평균 0, 표준편차를 각각 0, 1, √(2/n입력), √(2/(n입력+n출력))로 정한다. 비교 실험은 지정된 세 가지 방식으로 진행했다.

## 03 · 기울기 검증 보고서

`gradient_check.py`가 각 입력 원소를 ±10⁻⁵만큼 바꿔 `[L(x+ε)−L(x−ε)]/(2ε)`를 구한다. 상대 오차는 두 기울기 벡터 차의 L2 길이를 각 길이 합으로 나눈 값이다. 분모는 최소 10⁻¹²이다. 편미분이 불연속인 ReLU의 0은 검증 입력에서 피했다.

| 검증 대상 | 최대 상대 오차 |
|---|---:|
| 사칙연산과 공유 노드 | 7.8791×10⁻¹¹ |
| 벡터·행렬·배치 곱 | 1.4601×10⁻¹¹ |
| Linear의 입력, 가중치, 편향 | 5.5158×10⁻¹² |
| ReLU | 2.1296×10⁻¹² |
| Sigmoid | 1.3993×10⁻¹¹ |
| Softmax | 2.7396×10⁻¹¹ |
| 교차 엔트로피 | 6.2076×10⁻¹² |
| 여러 층을 연결한 계산 | 4.0905×10⁻¹¹ |

모든 입력별 오차가 기준 10⁻⁷ 미만이다. `verification.log`에 각 실행 결과가 있다. 별도로 SGD와 Adam 첫 갱신값과 기울기 초기화도 검사했다.

## 04 · 초기화 비교 실험

XOR은 두 입력이 다를 때만 1인 문제다. 2→16→2 신경망에 ReLU를 두고, 시드 42와 Adam 학습률 0.03을 고정했다. 네 입력을 한 배치로 100회 갱신했다. 0회는 첫 갱신 전 손실이다.

![같은 조건에서 초기화만 바꾼 XOR 손실 곡선. 세로축은 로그 눈금이다](figures/initialization.png)

| 초기화 | 0회 | 10회 | 50회 | 100회 | 정확도 |
|---|---:|---:|---:|---:|---:|
| Zero | 0.6931 | 0.6931 | 0.6931 | 0.6931 | 50% |
| Random | 2.3547 | 0.9791 | 0.3954 | 0.1012 | 100% |
| He | 1.0498 | 0.6817 | 0.1920 | 0.0338 | 100% |

0으로 시작하면 모든 은닉 출력이 0이다. 출력 가중치와 ReLU를 통과하는 기울기도 0이며, 두 정답이 같은 비율이어서 출력 편향의 미분도 상쇄된다. 50회 뒤에도 손실이 그대로였다. Random과 He는 네 문제를 모두 맞혔지만 He의 최종 손실이 더 낮았다. 같은 표준정규 난수를 사용해 입력 폭에 따라 크기만 조정한 한 시드의 결과다.

## 05 · MNIST 한 번 학습하기

[MNIST](https://www.tensorflow.org/datasets/catalog/mnist) 원본의 28×28 회색조 숫자를 784개 입력으로 펼쳤다. 784→128→10 구조, He 초기화, ReLU, Adam 학습률 0.001을 사용했다. 학습 이미지 60,000장을 섞고 배치 크기 128로 469회 갱신한 뒤 처음 보는 시험 이미지 10,000장을 판정했다.

**9,430개 정답, 정확도 94.30%**로 80% 기준을 넘었다. 예를 들어 숫자 4를 9로 분류한 사례가 39개 있었다. XOR은 학습 가능성을 보는 시험이고, MNIST 수치는 분리된 시험 세트의 성능이다.

`experiment.json`은 최종 수치와 XOR 확률, `learning_curve.csv`는 각 회차 손실, `mnist_predictions.csv`는 모든 시험 정답과 예측을 담는다.
