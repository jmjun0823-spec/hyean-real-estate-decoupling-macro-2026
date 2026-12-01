# hyean-real-estate-decoupling-macro-2026

한국은행 기준금리 3.25% 역전 환경(2015~2026 장기 시계열)에서 발생하는 국내 부동산 매매 시장 거래 절벽과 전월세 급등·월세화의 이원화 디커플링을 Python과 R로 교차 검증하는 정량 분석 저장소입니다.

## 실행 방법
```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
pytest -v
