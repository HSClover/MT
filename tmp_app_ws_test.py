"""src/app.py WebSocket 경로를 실제 NIKL 영상 프레임으로 끝까지 확인하는 임시 테스트."""
import asyncio
import json
import sys
import time

import cv2
import websockets

URL = sys.argv[1]
VIDEO = sys.argv[2]
FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 45


async def main() -> None:
    cap = cv2.VideoCapture(VIDEO)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 3))

    sent = 0
    with_person = 0
    last = None
    word_snapshots = []
    latencies = []
    t0 = time.time()

    async with websockets.connect(URL, max_size=None, open_timeout=30) as ws:
        for _ in range(FRAMES):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (480, 360))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if not ok:
                break
            f_start = time.time()
            await ws.send(buf.tobytes())
            data = json.loads(await ws.recv())
            latencies.append(time.time() - f_start)
            sent += 1
            if len(data.get("keypoints", [])) == 17:
                with_person += 1
            if data.get("words") != (last or {}).get("words"):
                word_snapshots.append(data.get("words"))
            last = data

        # 리파이너는 단어 유입 후 1초 공백이 있어야 문장을 만든다.
        # 그래서 마지막 프레임을 보내기 전에 일부러 쉬었다가 한 장 더 보낸다.
        await asyncio.sleep(1.6)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 3))
            ok, frame = cap.read()
        if ok:
            frame = cv2.resize(frame, (480, 360))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if ok:
                await ws.send(buf.tobytes())
                last = json.loads(await ws.recv())
                sent += 1
                if last.get("words") != word_snapshots[-1:]:
                    word_snapshots.append(last.get("words"))

    cap.release()
    print(f"[*] 전송 프레임 {sent}개 / 관절 17개 검출된 프레임 {with_person}개")
    if latencies:
        lat = sorted(latencies)
        print(
            f"    프레임 왕복 평균 {sum(lat)/len(lat):.3f}초 / 중앙값 {lat[len(lat)//2]:.3f}초 / "
            f"최대 {lat[-1]:.3f}초 -> 처리 속도 {len(lat)/sum(lat):.2f} FPS"
        )
    if last is not None:
        kp = last["keypoints"]
        print(f"    마지막 회신 keys={sorted(last.keys())}")
        if kp:
            print(f"    관절 예시(x,y,conf) = {kp[5]} / 어깨 좌우 = {kp[5]}, {kp[6]}")
        print(f"    words 변경 과정 = {word_snapshots}")
        print(f"    문장 = {last['sentence']}")


asyncio.run(main())
