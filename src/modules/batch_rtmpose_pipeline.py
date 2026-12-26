"""원천 MP4 .zip 파일 순차 처리 파이프라인 (RTMPose-WholeBody 133점).

디스크 여유 공간을 아끼기 위해 .zip 파일을 1개씩 순차 처리한다:
  1) .zip 1개를 임시 폴더(_tmp_extract/<stem>)에 압축 해제
  2) RTMPose-WholeBody 133점 .npy 추출 (이미 있는 .npy는 자동 건너뜀)
  3) 추출 결과 검증 (failed == 0 && mp4_count > 0)
  4) 임시 압축 해제 폴더 삭제
  5) --delete-zip 옵션이고 검증 통과 시에만 원본 .zip 삭제
  6) 진행 상태를 data/processed/batch_rtmpose_progress.json에 기록 (중단 후 재개 가능)

추출과 학습을 분리하므로, zip 순서와 무관하게 최종적으로 모든 .npy가 모인 뒤
rtmpose_extractor.py cache + word_extractor.py train --rtmpose 로 전체를 섞어 학습한다.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.modules.rtmpose_config import RTMPOSE_KEYPOINTS_DIR
from src.modules.rtmpose_extractor import (
    RTMPoseWholebodyTracker,
    build_cache,
)

TMP_EXTRACT_ROOT = RAW_DATA_DIR / "_tmp_extract"
FAILED_VIDEOS_ROOT = RAW_DATA_DIR / "_failed_videos"
PROGRESS_JSON = PROCESSED_DATA_DIR / "batch_rtmpose_progress.json"
DEFAULT_MORPHEME_DIR = PROCESSED_DATA_DIR / "morpheme"


def load_progress() -> Dict[str, dict]:
    if not PROGRESS_JSON.exists():
        return {}
    try:
        return json.loads(PROGRESS_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_progress(progress: Dict[str, dict]) -> None:
    PROGRESS_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PROGRESS_JSON)


def _find_fast_extractor() -> Optional[str]:
    """외부 셸에서 사용 가능한 네이티브 압축 해제 CLI(NanaZipC / 7z)를 찾는다."""
    for exe in ("NanaZipC", "NanaZipC.exe", "7z", "7z.exe"):
        found = shutil.which(exe)
        if found:
            return found
    return None


def extract_zip_safe(zip_path: Path, dest_dir: Path) -> int:
    """zip 파일을 dest_dir에 풀고 추출된 MP4 개수를 반환한다.

    NanaZipC / 7z가 있으면 고속 네이티브로 해제하고, 실행 불가 시 Python zipfile로 폴백한다.
    """
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    extractor = _find_fast_extractor()
    used_native = False
    if extractor:
        try:
            print(f"[*] 고속 압축 해제 ({Path(extractor).name}): {zip_path.name}")
            cmd = [extractor, "x", str(zip_path), f"-o{dest_dir}", "-y", "-bsp1"]
            result = subprocess.run(cmd)
            if result.returncode != 0:
                raise RuntimeError(f"{Path(extractor).name} 종료 코드 {result.returncode}")
            used_native = True
        except OSError as exc:
            print(f"[!] {Path(extractor).name} 실행 불가({exc}) -> Python zipfile로 대체합니다.")
            shutil.rmtree(dest_dir, ignore_errors=True)
            dest_dir.mkdir(parents=True, exist_ok=True)

    if not used_native:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.namelist()
            for name in tqdm(members, desc=f"압축 해제 {zip_path.name}", leave=False):
                zf.extract(name, dest_dir)

    mp4s = [
        p for p in dest_dir.rglob("*.mp4")
        if not p.name.endswith(("_L.mp4", "_R.mp4"))
    ]
    return len(mp4s)


_WORKER_TRACKER: Optional[RTMPoseWholebodyTracker] = None
_WORKER_DET_INTERVAL: int = 5


def _init_worker(rtm_mode: str, device: str, det_interval: int) -> None:
    global _WORKER_TRACKER, _WORKER_DET_INTERVAL
    _WORKER_DET_INTERVAL = max(1, int(det_interval))
    _WORKER_TRACKER = RTMPoseWholebodyTracker(mode=rtm_mode, device=device)


def _process_one_video(args: Tuple[str, str]) -> Tuple[str, str, str]:
    """(status, video_name, error_msg) 반환. status in {'done', 'skipped', 'failed'}."""
    mp4_str, save_dir_str = args
    mp4 = Path(mp4_str)
    save_dir = Path(save_dir_str)
    out_path = save_dir / f"{mp4.stem}.npy"
    if out_path.exists():
        return "skipped", mp4.name, ""

    tmp_path = save_dir / f"{mp4.stem}.{os.getpid()}.tmp.npy"
    try:
        if _WORKER_TRACKER is None:
            raise RuntimeError("Worker tracker not initialized")
        seq = _WORKER_TRACKER.extract_video(mp4, det_interval=_WORKER_DET_INTERVAL)
        if len(seq) == 0:
            return "failed", mp4.name, "0 frames extracted"
        np.save(tmp_path, seq, allow_pickle=False)
        tmp_path.replace(out_path)
        return "done", mp4.name, ""
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return "failed", mp4.name, str(exc)


def _should_skip_zip(entry: Optional[dict], retry_failed: bool) -> bool:
    if not entry:
        return False
    if entry.get("completed", False):
        return True
    if not retry_failed and int(entry.get("failed", 0)) > 0 and (int(entry.get("done", 0)) + int(entry.get("skipped", 0))) > 0:
        return True
    return False


def run_batch(
    raw_dir: Path = RAW_DATA_DIR,
    save_dir: Path = RTMPOSE_KEYPOINTS_DIR,
    rtm_mode: str = "balanced",
    device: str = "cuda",
    workers: int = 3,
    det_interval: int = 5,
    delete_zip: bool = False,
    max_failed_to_keep: int = 10,
    retry_failed: bool = False,
    only: str = "",
    exclude: str = "",
    max_zips: int = 0,
    smallest_first: bool = True,
    limit_per_zip: int = 0,
) -> None:
    zips: List[Path] = [
        p for p in raw_dir.glob("*video*.zip")
        if p.is_file()
        and (not only or only in p.name)
        and (not exclude or exclude not in p.name)
    ]
    if smallest_first:
        zips.sort(key=lambda p: p.stat().st_size)
    else:
        zips.sort(key=lambda p: p.name)

    progress = load_progress()
    pending = [z for z in zips if not _should_skip_zip(progress.get(z.name), retry_failed=retry_failed)]
    if max_zips > 0:
        pending = pending[:max_zips]

    workers = max(1, int(workers))
    det_interval = max(1, int(det_interval))
    print(
        f"[*] 대상 원천 zip: {len(zips)}개 | 완료: {len(zips) - len(pending)}개 | "
        f"처리 예정: {len(pending)}개 (workers={workers}, det_interval={det_interval}, "
        f"delete_zip={delete_zip}, mode={rtm_mode}, device={device})"
    )
    if not pending:
        print("[v] 처리할 원천 zip이 없습니다.")
        return

    save_dir.mkdir(parents=True, exist_ok=True)
    tracker = RTMPoseWholebodyTracker(mode=rtm_mode, device=device) if workers == 1 else None
    pool: Optional[ProcessPoolExecutor] = (
        ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(rtm_mode, device, det_interval),
        )
        if workers > 1
        else None
    )

    try:
        for idx, zip_path in enumerate(pending, start=1):
            started = time.time()
            size_gb = zip_path.stat().st_size / (1024 ** 3)
            print(f"\n=== [{idx}/{len(pending)}] {zip_path.name} ({size_gb:.2f} GB) ===")

            extract_dir = TMP_EXTRACT_ROOT / zip_path.stem
            try:
                mp4_count = extract_zip_safe(zip_path, extract_dir)
                print(f"[*] 압축 해제 완료: 메인 MP4 {mp4_count:,}개")
                if mp4_count == 0:
                    raise RuntimeError("추출된 메인 MP4 파일이 0개입니다.")

                mp4s = sorted(
                    p for p in extract_dir.rglob("*.mp4")
                    if not p.name.endswith(("_L.mp4", "_R.mp4"))
                )
                if limit_per_zip > 0:
                    mp4s = mp4s[:limit_per_zip]

                done = 0
                skipped = 0
                failed = 0
                failed_names: List[str] = []

                if workers == 1:
                    assert tracker is not None
                    for mp4 in tqdm(mp4s, desc=f"RTMPose {zip_path.stem}"):
                        out_path = save_dir / f"{mp4.stem}.npy"
                        if out_path.exists():
                            skipped += 1
                            continue
                        tmp_path = save_dir / f"{mp4.stem}.tmp.npy"
                        try:
                            seq = tracker.extract_video(mp4, det_interval=det_interval)
                            if len(seq) == 0:
                                failed += 1
                                failed_names.append(mp4.name)
                                continue
                            np.save(tmp_path, seq, allow_pickle=False)
                            tmp_path.replace(out_path)
                            done += 1
                        except Exception as exc:
                            if tmp_path.exists():
                                tmp_path.unlink(missing_ok=True)
                            tqdm.write(f"[!] 추출 실패 ({mp4.name}): {exc}")
                            failed += 1
                            failed_names.append(mp4.name)
                else:
                    todo_items = []
                    for mp4 in mp4s:
                        if (save_dir / f"{mp4.stem}.npy").exists():
                            skipped += 1
                        else:
                            todo_items.append((str(mp4), str(save_dir)))

                    if todo_items:
                        assert pool is not None
                        futures = [pool.submit(_process_one_video, item) for item in todo_items]
                        for fut in tqdm(
                            as_completed(futures),
                            total=len(futures),
                            desc=f"RTMPose(x{workers}) {zip_path.stem}",
                        ):
                            status, name, err = fut.result()
                            if status == "done":
                                done += 1
                            elif status == "skipped":
                                skipped += 1
                            else:
                                failed += 1
                                failed_names.append(name)
                                tqdm.write(f"[!] 추출 실패 ({name}): {err}")

                elapsed = round(time.time() - started, 1)
                accounted_all = (limit_per_zip == 0) and ((done + skipped + failed) == mp4_count)
                can_keep_failed_only = (
                    accounted_all
                    and failed > 0
                    and max_failed_to_keep > 0
                    and failed <= max_failed_to_keep
                )

                saved_failed_videos: List[str] = []
                if can_keep_failed_only:
                    failed_out_dir = FAILED_VIDEOS_ROOT / zip_path.stem
                    failed_out_dir.mkdir(parents=True, exist_ok=True)
                    mp4_by_name = {p.name: p for p in mp4s}
                    for fname in failed_names:
                        src_mp4 = mp4_by_name.get(fname)
                        if src_mp4 and src_mp4.is_file():
                            dst_mp4 = failed_out_dir / fname
                            shutil.copy2(src_mp4, dst_mp4)
                            saved_failed_videos.append(str(dst_mp4))
                    print(
                        f"[*] 소수 실패 영상 {len(saved_failed_videos)}개 별도 보관 -> {failed_out_dir}"
                    )

                verified_ok = accounted_all and (
                    failed == 0 or (can_keep_failed_only and len(saved_failed_videos) == failed)
                )

                # 임시 압축 해제 폴더 정리
                if extract_dir.exists():
                    shutil.rmtree(extract_dir)

                deleted_zip = False
                if delete_zip and verified_ok:
                    try:
                        zip_path.unlink()
                        deleted_zip = True
                        print(f"[*] 검증 통과 -> 원본 zip 삭제 완료: {zip_path.name}")
                    except PermissionError as exc:
                        print(f"[!] 파일 잠금으로 zip 삭제 실패({zip_path.name}): {exc}")
                elif delete_zip and not verified_ok:
                    print(
                        f"[!] 검증 미통과 (done={done}, skipped={skipped}, failed={failed}, "
                        f"mp4={mp4_count}, limit={limit_per_zip}) -> 원본 zip 보존: {zip_path.name}"
                    )

                progress[zip_path.name] = {
                    "completed": verified_ok and (deleted_zip or not delete_zip),
                    "mp4_count": mp4_count,
                    "done": done,
                    "skipped": skipped,
                    "failed": failed,
                    "failed_samples": failed_names[:20],
                    "saved_failed_videos": saved_failed_videos,
                    "deleted_zip": deleted_zip,
                    "elapsed_sec": elapsed,
                }
                save_progress(progress)
                print(
                    f"[v] 완료 ({elapsed}s) | 신규 {done:,} | 기존 {skipped:,} | "
                    f"실패 {failed:,} | zip삭제={deleted_zip}"
                )

            except Exception as exc:
                print(f"[!] zip 처리 오류 ({zip_path.name}): {exc}")
                if extract_dir.exists():
                    shutil.rmtree(extract_dir, ignore_errors=True)
                progress[zip_path.name] = {
                    "completed": False,
                    "error": str(exc),
                    "deleted_zip": False,
                    "elapsed_sec": round(time.time() - started, 1),
                }
                save_progress(progress)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="원천 MP4 zip 순차 압축 해제 + RTMPose 133점 추출")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--save-dir", type=Path, default=RTMPOSE_KEYPOINTS_DIR)
    parser.add_argument("--morpheme-dir", type=Path, default=DEFAULT_MORPHEME_DIR)
    parser.add_argument("--rtm-mode", choices=("performance", "balanced", "lightweight"), default="balanced")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=3, help="병렬 추출 워커 수(1=단일 프로세스)")
    parser.add_argument("--det-interval", type=int, default=5, help="사람 검출기(yolox) 실행 주기(프레임 단위)")
    parser.add_argument("--delete-zip", action="store_true", help="검증 통과 시 원본 zip 삭제")
    parser.add_argument(
        "--max-failed-to-keep",
        type=int,
        default=10,
        help="실패 영상 수가 이 값 이하이면 실패 MP4만 _failed_videos/로 보관 후 원본 zip 삭제 (0=비활성)",
    )
    parser.add_argument("--retry-failed", action="store_true", help="이전 실행에서 일부 손상 파일로 실패했던 zip도 재시도")
    parser.add_argument("--only", default="", help="특정 문자열을 포함한 zip만 처리")
    parser.add_argument("--exclude", default="", help="특정 문자열을 포함한 zip은 제외")
    parser.add_argument("--max-zips", type=int, default=0, help="최대 처리 zip 수(0=전체)")
    parser.add_argument("--limit-per-zip", type=int, default=0, help="zip당 테스트 영상 수 상한(0=전체)")
    parser.add_argument("--build-cache", action="store_true", help="추출 완료 후 feat_cache_rtmpose 빌드")
    parser.add_argument("--classes", type=int, default=100)
    parser.add_argument("--min-samples", type=int, default=2)
    args = parser.parse_args()

    run_batch(
        raw_dir=args.raw_dir,
        save_dir=args.save_dir,
        rtm_mode=args.rtm_mode,
        device=args.device,
        workers=args.workers,
        det_interval=args.det_interval,
        delete_zip=args.delete_zip,
        max_failed_to_keep=args.max_failed_to_keep,
        retry_failed=args.retry_failed,
        only=args.only,
        exclude=args.exclude,
        max_zips=args.max_zips,
        limit_per_zip=args.limit_per_zip,
    )

    if args.build_cache:
        build_cache(
            npy_dir=args.save_dir,
            morpheme_root=args.morpheme_dir,
            num_classes=args.classes,
            min_samples_per_class=args.min_samples,
        )


if __name__ == "__main__":
    main()
