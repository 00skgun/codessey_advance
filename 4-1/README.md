# A4-1 · 리뷰 검색과 문서 분류

검색어와 가까운 문장을 찾는 일과 그 문장이 긍정적인지 판별하는 일을 같은 단어 벡터로 풀었다. 검색 결과에 부정적인 리뷰가 올라오는 이유도 두 작업의 차이로 설명할 수 있다.

## 01 · 구현 요약

`data/reviews.csv`의 영문 음식점 리뷰 740개를 사용한다. Python 3.12에서 아래 명령으로 재현했다. 기본 실행에 다운로드는 필요 없다.

```powershell
python -m pip install -r requirements.txt
python main.py --query "good food service" --topk 5
python main.py --evaluate
```

**정제와 토큰화**  소문자로 바꾸고 축약형의 부정을 not으로 풀었다. 영문자만 남기고 한 글자, 관사, 대명사 등은 제외한다. 흔한 기능어 때문에 서로 다른 리뷰가 가깝게 보이는 현상을 줄이기 위해서다. not, no, never는 긍정과 부정의 구분에 필요하므로 보존한다. 유사어의 의미와 강도가 달라질 수 있어 good과 great은 합치지 않았다.

**가중치 계산**  `main.py`의 `Tfidf.counts`가 문서마다 단어가 등장한 횟수를 센다. 문서 수 N, 특정 단어가 있는 문서 수 df에 대해 `idf = ln((1+N)/(1+df)) + 1`을 곱한다. 한 리뷰 안에서 여러 번 나와도 df는 한 번만 증가한다. 각 행을 L2 길이로 나누고 길이가 0이면 영벡터로 둔다.

**검색과 분류**  검색은 전체 문서로 어휘를 만들고 같은 IDF를 질의에 적용한다. 길이가 1인 두 벡터의 내적은 코사인 유사도다. 내림차순 정렬 후 동점일 때 원본 순서를 유지한다. 등록된 단어가 없는 질의는 빈 목록을 반환한다. 분류에서는 원문을 먼저 나눠 학습 문서로만 어휘와 IDF를 구하고 로지스틱 회귀에 넣었다.

## 02 · 검증과 실험

```text
0.94283  Y0690  Good food , good service .
0.80775  Y0606  The food is good.
0.69875  Y0974  The food wasn't good.
0.64435  Y0300  The food was excellent and service was very good.
0.63131  Y0336  Great service and food.
```

세 번째 문서는 food와 good을 공유하지만 평가는 부정적이다. 단어의 겹침만으로 검색한 점수는 감성 확률과 의미가 다르다.

검증에만 사용한 `TfidfVectorizer`는 직접 만든 어휘와 tokenizer를 공유한다. `token_pattern=None, lowercase=False, sublinear_tf=False, smooth_idf=True, norm='l2', use_idf=True, binary=False`로 고정했다. 이 비교는 가중치 계산과 정규화를 검증하며 토큰화의 품질은 별도 문제다.

| 검증 항목 | 측정값 |
|---|---:|
| 계층 분할, random_state=42 | 학습 592 / 시험 148 |
| 학습 어휘 | 1,285개 |
| 최대 절대 오차, 학습 / 시험 | 2.22×10⁻¹⁶ / 1.11×10⁻¹⁶ |
| 정확도 | 125/148 = 84.46% |
| 긍정 F1 / Macro F1 | 0.8497 / 0.8444 |

![세로는 정답, 가로는 예측이다. 부정 13건과 긍정 10건을 틀렸다](outputs/confusion.png)

원본 수치는 `outputs/validation.json`, 23개 오분류의 단어별 로짓 기여도와 미등록 어휘는 `outputs/errors.csv`에서 볼 수 있다.

## 03 · 한계와 개선 방향

단어 순서를 버리는 BoW 방식에서는 같은 단어도 쓰인 위치에 따라 달라지는 뜻을 놓친다. 아래 숫자는 해당 토큰의 TF-IDF 값에 회귀 계수를 곱한 값이다. 양수는 긍정 방향이다.

| ID | 정답 → 예측 | 실제 원인 |
|---|---|---|
| Y0177 | 부정 → 긍정 | 불만을 나타내는 leaves와 desired가 학습 어휘에 없어 here의 +0.364가 두드러졌다. |
| Y0489 | 부정 → 긍정 | rarely의 −0.108보다 good의 +0.673이 컸다. ‘드물게 좋은’이라는 제한을 놓쳤다. |
| Y0829 | 부정 → 긍정 | at best는 ‘기껏해야’라는 한정 표현이다. at을 제거하고 best만 +0.335로 반영했다. |
| Y0740 | 긍정 → 부정 | 불평할 일이 없었다는 말에서 complain을 몰라 never의 −0.724가 남았다. |
| Y0440 | 긍정 → 부정 | not이 수식하는 대상은 familiar다. 추천 문구 check it out까지 부정으로 처리했다. |
| Y0719 | 긍정 → 부정 | 빠져들었다는 뜻의 hooked가 미등록이라 after와 bite 등의 음수 기여만 남았다. |

후속 실험에서는 검증 세트를 따로 두고 연속 단어 쌍으로 부정 범위를 보존하는 방식과 희귀 어휘 보완 방식을 나누어 비교할 수 있다.

**데이터 출처**  D. Kotzias (2015), [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kotzias 외, [From Group to Individual Labels Using Deep Features](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences), KDD 2015. Yelp 부분에서 중복, 이름 후보, 숫자·연락처 및 건강·가족 관련 문장을 보수적으로 걸러내고 원문 행 ID를 붙였다. `python prepare.py`가 원본 ZIP을 확인해 다시 만든다. 필터가 일반 고유명사도 제거해 표본 분포에 영향을 줄 수 있다.
