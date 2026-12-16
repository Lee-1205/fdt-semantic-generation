# 단어의 의미 전이와 문맥 메모리

[판정과 한국어 연구 보고](../../docs/2026-12-16/word-context.md)

저장소의 최상위 경로에서 Python 3.10 이상으로 `python -B studies/word-context/verify.py`를 실행하면 소스의 SHA-256, 파이썬 문법, 집계 산술을 확인한다. 실행에 모델이나 네트워크 연결은 필요하지 않다. 전체 재실험은 연구용 Windows 환경, 해당 모델 조각, 이전 V817·818·821 및 실행 감독 코드가 필요하다. 원문, 원시 특징, 학습 가중치는 로컬에 보존했다.

V877은 조각 빈도로 표면형을 조절하고 V878은 자기 위치를 뺀 문맥 메모리의 분산 쓰기와 균일 쓰기를 비교한다. V879는 저장된 텐서에서 판독을 재구성하고 훈련 표지만으로 비교 모형을 만든다. V880은 저장된 예측을 별도로 채점한다. results.json의 web은 주석 1,118개 중 정답 수, new는 의미 주석 훈련에서 기본형이 빠진 명사 129개 중 정답 수, cold는 그중 V784 미노출 조각을 포함하는 46건의 정답 수다. pairs는 같은 조각열과 품사의 다른 용례 47쌍 중 양쪽 적중 수다. geometry는 다른 문서의 다른 기본형을 상대로 한 범주별 코사인 유사도 순위다.

주석 출처는 [UD English EWT r2.17](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17) 및 [STREUSLE](https://github.com/nert-nlp/streusle)의 저자·기여자다. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 자료에서 리뷰의 단일 단어 범주를 골라 조각 위치에 대응시켰다. 이 폴더에는 연구 코드와 집계만 수록했다.
