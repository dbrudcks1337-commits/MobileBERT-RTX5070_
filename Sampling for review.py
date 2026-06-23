"""
사람이 직접 검토할 후보 댓글 추출 스크립트
- RTX 5070 언급 + 적당한 길이(5~40단어) 댓글을 넓게 추출 (최대 10,000개)
- VADER 라벨/점수도 참고용으로 같이 표시
- 사람이 이 안에서 직접 보고 골라서 긍정500/중립1000/부정500을 채움
"""

import pandas as pd
import os


def extract_candidates():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(current_dir, "rtx5070_labeled.csv")

    print("📂 라벨링 데이터 로드 중...")
    df = pd.read_csv(input_path, encoding='utf-8-sig')
    df = df.dropna(subset=['Text'])
    print(f"✅ 전체 데이터: {len(df)}개")

    # 1. RTX 5070 직접 언급된 댓글만
    df['has_5070'] = df['Text'].apply(lambda x: '5070' in str(x).lower())
    df_filtered = df[df['has_5070']].drop(columns=['has_5070']).reset_index(drop=True)
    print(f"'5070' 언급 댓글: {len(df_filtered)}개")

    # 2. 적당한 길이만 (5~40단어) - 너무 짧거나 기술토론처럼 너무 긴 건 제외
    df_filtered['word_count'] = df_filtered['Text'].apply(lambda x: len(str(x).split()))
    df_filtered = df_filtered[(df_filtered['word_count'] >= 5) & (df_filtered['word_count'] <= 40)]
    df_filtered = df_filtered.drop(columns=['word_count']).reset_index(drop=True)
    print(f"5~40단어 범위 댓글: {len(df_filtered)}개")

    # 3. 최대 10,000개로 제한 (너무 많으면 검토 부담)
    MAX_CANDIDATES = 10000
    if len(df_filtered) > MAX_CANDIDATES:
        df_filtered = df_filtered.sample(n=MAX_CANDIDATES, random_state=2026).reset_index(drop=True)

    print(f"최종 후보 댓글: {len(df_filtered)}개")

    # 4. 사람이 직접 채울 컬럼 구성
    df_filtered['Human_Label'] = ''  # 직접 채워야 함: 0=부정, 1=중립, 2=긍정, (비워두면 미사용)
    df_filtered['Comment_KR'] = ''

    out = df_filtered[['Text', 'Comment_KR', 'vader_score', 'Sentiment', 'Human_Label']]
    out.columns = ['원문댓글', '한글번역(직접입력)', 'VADER점수', 'VADER라벨(참고용)', '사람라벨(0부정/1중립/2긍정,해당없으면 공백)']

    output_path = os.path.join(current_dir, "rtx5070_candidates.xlsx")
    out.to_excel(output_path, index=False, engine='openpyxl')

    print(f"\n✅ 저장 완료: {output_path}")
    print("\n📌 검토 방법:")
    print("  1. rtx5070_candidates.xlsx 엑셀로 열기 (또는 먼저 translate_comments.py로 번역)")
    print("  2. 댓글을 보면서 명확한 긍정/중립/부정으로 보이는 것에만 사람라벨 입력")
    print("  3. 긍정 500개, 중립 1000개, 부정 500개가 채워지면 검토 종료")
    print("  4. 라벨을 안 채운(공백) 행은 자동으로 제외됨")
    print("  5. finalize_human_labels.py 실행 → 최종 2,000개 학습 데이터 추출")


if __name__ == "__main__":
    extract_candidates()