import pandas as pd
from deep_translator import GoogleTranslator
from tqdm import tqdm
import os
import time

def translate_comments():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(current_dir, "rtx5070_candidates.xlsx")

    print("📂 후보 파일 로드 중...")
    df = pd.read_excel(input_path, engine='openpyxl')
    texts = df.iloc[:, 0].tolist()

    print(f"✅ 총 {len(texts)}개 댓글 번역 시작...")
    print("⏱️ 시간이 걸릴 수 있어요. 끝나면 알려드릴게요!")
    translator = GoogleTranslator(source='auto', target='ko')
    translations = []

    for i, text in enumerate(tqdm(texts)):
        try:
            translated = translator.translate(str(text)[:4000])
            translations.append(str(translated) if translated else str(text))
        except:
            translations.append(str(text))
        if i % 50 == 0 and i > 0:
            time.sleep(1)

    result_df = pd.DataFrame({
        '원문댓글': texts,
        '한글번역': translations,
        'VADER점수': df.iloc[:, 2].tolist(),
        'VADER라벨(참고용)': df.iloc[:, 3].tolist(),
        '사람라벨(0부정/1중립/2긍정/비워두면제외)': [''] * len(texts)
    })

    # 백업 먼저 저장
    backup_path = os.path.join(current_dir, "rtx5070_candidates_translated_backup.csv")
    result_df.to_csv(backup_path, index=False, encoding='utf-8-sig')
    print(f"\n✅ 백업 저장 완료: rtx5070_candidates_translated_backup.csv")

    try:
        output_path = os.path.join(current_dir, "rtx5070_candidates_translated.csv")
        result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"✅ 최종 저장 완료: rtx5070_candidates_translated.csv")
    except PermissionError:
        print("⚠️ 파일이 열려있어 저장 실패! 백업 파일 사용하세요.")

    print("\n📌 이제 rtx5070_candidates_translated.csv 열어서")
    print("   '사람라벨' 컬럼에 0/1/2 채워나가면 돼요!")
    print("   긍정 500개, 중립 1000개, 부정 500개 채우면 완료!")


if __name__ == "__main__":
    translate_comments()