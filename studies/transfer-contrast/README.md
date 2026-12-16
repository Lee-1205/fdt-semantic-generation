# 단어 의미 전이와 문맥 메모리 간섭

[연구 판단과 한국어 보고서](../../docs/2026-12-16/transfer-contrast.md)

저장소 최상위에서 Python 3.10 이상으로 `python -B studies/transfer-contrast/verify.py`를 실행하면 연구 코드 17개의 SHA-256, 파이썬 문법, 저장된 집계의 산술 일관성을 확인한다. 이 검사는 네트워크와 모델을 사용하지 않는다. 전체 실험을 재현하려면 Windows와 CUDA 연구 환경, V784 고정 가중치, V817·V872 자료 및 특성, 기존 공통 모듈과 감독 코드가 필요하다. 학습 가중치, 문서 원문과 행별 기록은 로컬에 보존했다.

V881은 문서 기준 자료 분리와 직접 작성한 16개 단어 대조군을 준비한다. V882는 고정 인코더에서 표현을 만들고 출력기를 확인한다. V883은 별도 의미 분류기를 네 조건에서 학습한다. V884와 V885가 판독 및 거리와 분류 정확도를 검산한다. V886은 기억 교환과 혼합 보정을 시험하고 V887이 토큰별로 검산한다. results.json의 metrics는 분류와 거리, decoder는 실제 복원과 교환을 기록한다. decoder.results.web은 5개 자료 묶음을 포함한다. metrics의 EWT 개발 집합은 그중 하나다.

[UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.17) · [STREUSLE](https://github.com/nert-nlp/streusle) · [UD English GUM](https://github.com/UniversalDependencies/UD_English-GUM/tree/r2.18) · [GUM](https://corpling.uis.georgetown.edu/gum/). 원자료는 해당 프로젝트의 이용 조건을 따른다.
