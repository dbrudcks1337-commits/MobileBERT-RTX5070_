"""
수집 대상 영상의 메타데이터(채널명, 구독자수, 영상제목, 날짜, 조회수, 좋아요수, 댓글수) 수집
- yt-dlp 라이브러리 사용
"""

import yt_dlp
import pandas as pd
import os

VIDEO_URLS = [
    "https://www.youtube.com/watch?v=rUaztYdgoj0",
    "https://www.youtube.com/watch?v=ntSylZ1Bp1Y",
    "https://www.youtube.com/watch?v=qPGDVh_cQb0",
    "https://www.youtube.com/watch?v=BX4y9t-BjXg",
    "https://www.youtube.com/watch?v=PXRu0d8fznI",
    "https://www.youtube.com/watch?v=4PKzsj4OLmc",
    "https://www.youtube.com/watch?v=g7yNt5PDCLM",
    "https://www.youtube.com/watch?v=ZMC0ySge530",
    "https://www.youtube.com/watch?v=YOjvmqENeKk",
    "https://www.youtube.com/watch?v=q3fnU0eK0So",
    "https://www.youtube.com/watch?v=bTA5EWEhjUs",
    "https://www.youtube.com/watch?v=jp-_WP1PFgw",
    "https://www.youtube.com/watch?v=-GvLt7DIhiU",
    "https://www.youtube.com/watch?v=D6anpTqpyDM",
    "https://www.youtube.com/watch?v=IktcKqvUhKA",
    "https://www.youtube.com/watch?v=GWJX4TAdPZA",
    "https://www.youtube.com/watch?v=7UYILx7jv9s",
    "https://www.youtube.com/watch?v=Z9xGUuXUcQg",
    "https://www.youtube.com/watch?v=PvYG3dlwz9w",
    "https://www.youtube.com/watch?v=TaCorPpKLcg",
    "https://www.youtube.com/watch?v=6DcYu3ImTgk",
    "https://www.youtube.com/watch?v=YOoydMZoBWs",
]

def get_info():
    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'no_warnings': True,
    }

    results = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for i, url in enumerate(VIDEO_URLS, 1):
            try:
                info = ydl.extract_info(url, download=False)
                results.append({
                    '번호': i,
                    '채널명': info.get('channel', 'N/A'),
                    '구독자수': info.get('channel_follower_count', 'N/A'),
                    '영상제목': info.get('title', 'N/A'),
                    '업로드날짜': info.get('upload_date', 'N/A'),
                    '조회수': info.get('view_count', 'N/A'),
                    '좋아요수': info.get('like_count', 'N/A'),
                    '댓글수': info.get('comment_count', 'N/A'),
                    'URL': url,
                })
                print(f"✅ [{i}/{len(VIDEO_URLS)}] {info.get('title', 'N/A')[:50]}")
            except Exception as e:
                print(f"❌ [{i}/{len(VIDEO_URLS)}] 오류: {e}")
                results.append({
                    '번호': i, '채널명': 'N/A', '구독자수': 'N/A',
                    '영상제목': 'N/A', '업로드날짜': 'N/A',
                    '조회수': 'N/A', '좋아요수': 'N/A', '댓글수': 'N/A',
                    'URL': url,
                })

    df = pd.DataFrame(results)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(current_dir, "video_info.csv")
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n✅ 저장 완료: {output_path}")
    print(df.to_string())


if __name__ == "__main__":
    get_info()
