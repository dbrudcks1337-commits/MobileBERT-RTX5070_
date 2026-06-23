"""
사람이 직접 라벨링한 rtx5070_candidates_translated.csv 에서
사람라벨이 채워진 행만 추려서 최종 학습 데이터로 정리
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


def finalize():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(current_dir, "rtx5070_candidates_translated.csv")

    print("📂 사람이 검토한 파일 로드 중...")
    df = pd.read_csv(input_path, encoding='utf-8-sig')

    # 컬럼명 정리
    df.columns = ['Text', 'Comment_KR', 'vader_score', 'VADER_Label', 'Human_Label']

    # 사람라벨이 채워진 행만 사용
    df['Human_Label'] = pd.to_numeric(df['Human_Label'], errors='coerce')
    df = df[df['Human_Label'].notna()].copy()
    df['Human_Label'] = df['Human_Label'].astype(int)

    total = len(df)
    pos = (df['Human_Label'] == 2).sum()
    neu = (df['Human_Label'] == 1).sum()
    neg = (df['Human_Label'] == 0).sum()

    print(f"\n📊 --- 사람 직접 라벨링 결과 ---")
    print(f"총 라벨링된 댓글: {total}개")
    print(f"긍정(2): {pos}개")
    print(f"중립(1): {neu}개")
    print(f"부정(0): {neg}개")

    # VADER와 일치율
    df['VADER_Label'] = pd.to_numeric(df['VADER_Label'], errors='coerce')
    match = (df['VADER_Label'] == df['Human_Label']).sum()
    print(f"\nVADER 라벨과 일치: {match}개 / {total}개 ({match/total*100:.1f}%)")
    print(f"VADER 라벨과 불일치: {total-match}개 ({(total-match)/total*100:.1f}%)")

    # 차트
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Human-Labeled Data Summary', fontsize=13, fontweight='bold')

    axes[0].bar(['Negative(0)', 'Neutral(1)', 'Positive(2)'], [neg, neu, pos],
                color=['#F44336', '#FFC107', '#4CAF50'], width=0.4)
    axes[0].set_title(f'Human Label Distribution (n={total})', fontsize=11)
    axes[0].set_ylabel('Count')

    mismatch = total - match
    if total > 0:
        axes[1].pie([match, mismatch], labels=['Match', 'Mismatch'],
                    colors=['#4CAF50', '#F44336'], autopct='%1.1f%%', startangle=90)
    axes[1].set_title('VADER vs Human Agreement', fontsize=11)

    plt.tight_layout()
    chart_path = os.path.join(current_dir, "chart_human_label_summary.png")
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✅ 차트 저장: chart_human_label_summary.png")

    # 최종 저장
    out = df[['Text', 'Human_Label']].copy()
    out.columns = ['Text', 'Sentiment']
    out_path = os.path.join(current_dir, "rtx5070_human_labeled.csv")
    out.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"✅ 최종 학습용 데이터 저장: rtx5070_human_labeled.csv ({len(out)}개)")
    print(f"\n➡️ 다음: MobileBERT-FineTune.py 에서 path를 rtx5070_human_labeled.csv 로 바꾸고 실행!")


if __name__ == "__main__":
    finalize()