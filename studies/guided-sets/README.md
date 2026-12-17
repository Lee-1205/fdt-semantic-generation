# 단어의 의미 집합을 유도하는 실험

[연구 보고서](../../docs/2026-12-17/guided-sets.md) · [집계](results.json) · [기존 분할](../transfer-contrast/README.md)

V900은 어의 빈도 순위를 버린 WordNet 3.1과 문서별로 분리한 SemCor 3.0을 사용한다. [NLTK 자료 목록](https://github.com/nltk/nltk_data/blob/gh-pages/index.xml)과 prepare_ed_v900.py에 원본 해시가 있다. SemCor 3.0의 변환자는 Rada Mihalcea이며 원자료와 WordNet은 Princeton University 자료다. EWT, STREUSLE, GUM의 출처와 사용 범위는 보고서에 적었다. 원자료, 단어 목록, 가중치와 개인 경로는 공개 묶음에서 제외했다.

V901은 이전 V784가 웹에서 출력한 형태 및 SemCor의 단어 형태를 사용한다. V902b는 독립 재현과 제거 실험이며 V903은 결과 채점이다. V904–906은 대분류를 지도하고 세부 집합을 문맥으로만 묶은 별도 분기다. V907은 대분류 확률을 보정한다. V908은 독립 읽기용 자산을 묶는다. 전체 정확도와 다의어 쌍의 공동 정답률이 반대로 움직였다.

## 공개 검산

이 폴더에서 Python 3으로 `python -B verify.py`를 실행하면 포함된 소스 해시와 집계 간의 관계를 검사한다. 모델 실행과 개별 예측 재채점은 로컬 연구 환경에서 수행했다. 기존 FDT 실행 트리와 V881–885 자료 및 토크나이저, 감독 모듈, Windows, PyTorch, NumPy, NVIDIA GPU를 사용했다. 기존 결과 경로는 재사용할 수 없다. 전체 학습을 독립 실행할 수 있는 배포판의 범위는 추후 별도로 정한다.
