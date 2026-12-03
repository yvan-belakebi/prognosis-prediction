"""Tile the registry WSIs listed across a tree of slide-list CSVs, using TRIDENT.

Usage:
    # What would run (dry-run):
    python tiling_from_csv_folders.py <csv_dir> --job_dir WSI/hrafn/trident
    # Actually run segmentation + patch coordinates, keeping only patches at
    # least 70% under the tissue mask:
    python tiling_from_csv_folders.py <csv_dir> --job_dir WSI/hrafn/trident \
        --staging_dir /local/scratch/staging --min_tissue_proportion 0.7 --run
    # Tile at a second magnification, reusing the masks of an earlier run,
    # with 8 of the machine's cores on the tiling:
    python tiling_from_csv_folders.py <csv_dir> --job_dir WSI/hrafn/trident \
        --staging_dir /local/scratch/staging --mag 20 --reuse_segmentation \
        --coords_workers 8 --run
    # Bypass staging and read the registry directly (the old, NAS-bound path):
    python tiling_from_csv_folders.py <csv_dir> --job_dir WSI/hrafn/trident \
        --no_staging --run

Reading the registry WSIs straight off the mounted NAS makes TRIDENT's random
per-tile reads slow. With --staging_dir, slides are copied to local disk in
chunks and tiled from there, then deleted; a background thread stages the next
chunk while the current one is tiled, so the NAS copy overlaps with the GPU
work. --chunk_size and --prefetch bound how much local disk is used at once
(roughly (prefetch + 1) chunks). A chunk is tiled by a single TRIDENT
invocation, so a larger chunk also amortizes TRIDENT's per-run model loading.

The tiles go back the same way: each chunk's TRIDENT job dir is written under
--output_staging_dir (--staging_dir by default) and copied into --job_dir by a
background thread once the chunk is done, so a mounted job_dir never blocks the
GPU. That matters even more than
staging the slides when --dump_patches is on, since every patch image is its own
small write. --no-output_staging writes straight to job_dir instead.

Segmentation is magnification-independent (TRIDENT's segmenters run at their
own fixed mag), so tiling the same slides at a second magnification only needs
the coords step: --reuse_segmentation drops the seg pass and tiles against the
masks the first run left in --job_dir. The new tiles land in their own
{mag}x_{patch_size}px_{overlap}px_overlap dir next to the old ones. Even
without the flag, a chunk's existing masks are copied into its staging job dir
first, so TRIDENT skips the slides it has already segmented instead of
re-segmenting them and overwriting their masks.

<csv_dir> is a folder of subfolders, each holding slide-list CSVs. The only
column required is `wsi_anon_name` or `ANON_name` (see file_for_hrafn.csv); any other columns
are ignored, so CSVs from different sources need not agree beyond that one
header. Every CSV found below <csv_dir> is read, and each slide is looked up in
the registry under {root}/{collection}/{year}_anon/{wsi_anon_name}{.svs,.ndpi},
where {year} is the prefix of the slide name ("{year}_{id}_ANON"). A `year`
column, where present, is ignored: it disagrees with the name prefix for a good
share of slides, and the prefix is the one that matches the registry. The CSVs
record neither the collection a slide lives in nor the format it was scanned in,
so every combination is tried and the first one on disk wins.

Each CSV is tiled into its own job dir, mirroring the CSV tree under --job_dir:
<csv_dir>/labA/a.csv is tiled into <job_dir>/labA/a/. A slide listed in two CSVs
is therefore tiled once per CSV. Slides are deduplicated within a CSV, and the
survivors are written to that job dir's TRIDENT `--custom_list_of_wsis` CSV,
whose `wsi` column holds paths relative to the registry root (passed to TRIDENT
as `--wsi_dir`). Slides missing from disk are reported and dropped, since
TRIDENT errors out on a list entry it cannot find.

--flat_job_dir drops the per-CSV subdir and tiles straight into --job_dir. It
is refused unless <csv_dir> holds exactly one CSV, since several CSVs sharing a
job dir would overwrite each other's slide_list.csv.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from collections import namedtuple

from nas_staging import (
    ChunkResult,
    StagedUnit,
    Writeback,
    child_env,
    chunked,
    format_command,
    run_with_retries,
    stage_and_process,
    verify_staged,
    wait_for_gpu,
)
from trident_io import coords_dir_name

REGISTRY_ROOT = "/forskning/hbe/2023-517496/RegistryWSIs"
COLLECTIONS = ("The Norwegian Kidney Biopsy Registry", "Kidney biopsies")
EXTENSIONS = (".svs", ".ndpi")
# Headers the slide name may sit under; the first one present in a row wins.
NAME_COLUMNS = ("wsi_anon_name", "ANON_name")
# Keep a patch only if at least this much of it sits under the segmentation
# mask. TRIDENT compares inclusively (>=), so 0.7 keeps a patch at exactly 70%.
MIN_TISSUE_PROPORTION = 0.7

TRIDENT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "external_repositories",
    "TRIDENT-main",
    "run_batch_of_slides.py",
)


def year_dir(name):
    """Return the "{year}_anon" dir for a slide name, or None if it has no year.

    Slide names are "{year}_{id}_ANON". The year prefix -- not the CSV's `year`
    column, which disagrees with it for a good share of slides -- is what
    matches the registry layout.
    """
    year = name.split("_", 1)[0]
    return f"{year}_anon" if year.isdigit() else None


def slide_candidates(csv_path, collections=COLLECTIONS, extensions=EXTENSIONS):
    """Return [(slide, [candidate rel paths])] for every slide listed in csv_path.

    `slide` is the collection- and extension-independent "{year}_anon/{name}"
    stem, so a slide keeps one identity across the places it might be stored. A
    row whose name carries no year gets no candidates, so it reports as
    unresolved instead of derailing the whole CSV.
    """
    slides = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = next(
                (row[col].strip() for col in NAME_COLUMNS if row.get(col)), ""
            )
            if not name:
                continue
            year = year_dir(name)
            if year is None:
                slides.append((f"?/{name}", []))
                continue
            slides.append(
                (
                    f"{year}/{name}",
                    [
                        f"{collection}/{year}/{name}{extension}"
                        for collection in collections
                        for extension in extensions
                    ],
                )
            )
    return slides


def candidate_rel_paths(csv_path, collections=COLLECTIONS, extensions=EXTENSIONS):
    """Return the candidate registry paths, relative to the root, for one CSV."""
    return [
        rel
        for _, rel_paths in slide_candidates(csv_path, collections, extensions)
        for rel in rel_paths
    ]


def candidate_paths(
    csv_path, root=REGISTRY_ROOT, collections=COLLECTIONS, extensions=EXTENSIONS
):
    """Return the candidate registry paths for every slide listed in csv_path."""
    return [
        f"{root}/{rel}"
        for rel in candidate_rel_paths(csv_path, collections, extensions)
    ]


def find_csvs(csv_dir):
    """Return every CSV below csv_dir, sorted."""
    return sorted(
        os.path.join(dirpath, name)
        for dirpath, _, names in os.walk(csv_dir)
        for name in names
        if name.lower().endswith(".csv")
    )


def resolve_slides(
    csv_path, root=REGISTRY_ROOT, collections=COLLECTIONS, extensions=EXTENSIONS
):
    """Resolve the slides listed in csv_path against the registry.

    Returns (found, missing): `found` holds the deduplicated relative paths of
    slides present on disk, `missing` the "{year}/{name}" stems that turned up
    in no collection under any extension.
    """
    # slide -> the relative path that exists on disk, or None if none does.
    resolved = {}
    for slide, rel_paths in slide_candidates(csv_path, collections, extensions):
        if resolved.get(slide) is not None:
            continue
        resolved[slide] = next(
            (rel for rel in rel_paths if os.path.exists(os.path.join(root, rel))), None
        )
    found = [rel for rel in resolved.values() if rel is not None]
    missing = [slide for slide, rel in resolved.items() if rel is None]
    return found, missing


def job_dir_for(csv_path, csv_dir, job_dir, flat=False):
    """Return the job dir for csv_path, mirroring its place in the csv_dir tree.

    With `flat`, job_dir itself is used, with no per-CSV subdir.
    """
    if flat:
        return job_dir
    relative = os.path.relpath(csv_path, csv_dir)
    return os.path.join(job_dir, os.path.splitext(relative)[0])


def write_custom_list(rel_paths, out_csv):
    """Write rel_paths as a TRIDENT --custom_list_of_wsis CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["wsi"])
        writer.writerows([rel] for rel in rel_paths)
    return out_csv


def tiling_commands(
    list_csv,
    job_dir,
    root=REGISTRY_ROOT,
    mag=20,
    patch_size=224,
    overlap=0,
    segmenter="hest",
    gpus=0,
    segment=True,
    coords_workers=1,
    patch_format=None,
    patch_quality=None,
    min_tissue_proportion=MIN_TISSUE_PROPORTION,
    dump_patches=True,
    seg_batch_size=None,
    skip_errors=True,
    clear_dead_locks=True,
):
    """Return the TRIDENT commands for the slides in list_csv.

    Both the seg and the coords pass, unless `segment` is False -- then only
    coords, tiling against masks an earlier run already wrote to job_dir.
    """
    common = [
        sys.executable,
        TRIDENT,
        "--wsi_dir",
        root,
        "--job_dir",
        job_dir,
        "--custom_list_of_wsis",
        list_csv,
    ]
    if skip_errors:
        # Let TRIDENT skip a slide that errors (recording it in its own
        # _logs_{segmentation,coords}.txt) and carry on with the rest of the
        # chunk, instead of aborting the whole invocation on the first failure.
        common += ["--skip_errors"]
    if clear_dead_locks:
        # A slide that errors under --skip_errors leaves its {name}.jpg.lock
        # behind (TRIDENT only removes it on KeyboardInterrupt), and a later run
        # then skips that slide as "locked by another worker" -- producing only
        # .jpg.lock files and no patches. Clear such orphaned locks from crashed
        # runs first; locks held by a live PID are kept, so this is safe here
        # where only one TRIDENT runs at a time.
        common += ["--clear_dead_locks"]
    seg = common + ["--task", "seg", "--segmenter", segmenter, "--gpus", str(gpus)]
    if seg_batch_size is not None:
        seg += ["--seg_batch_size", str(seg_batch_size)]
    coords = common + [
        "--task",
        "coords",
        "--mag",
        str(mag),
        "--patch_size",
        str(patch_size),
        "--overlap",
        str(overlap),
        "--min_tissue_proportion",
        str(min_tissue_proportion),
    ]
    if dump_patches:
        coords.append("--dump_patches")
        if patch_format:
            coords += ["--dump_patches_format", patch_format]
        if patch_quality is not None:
            coords += ["--dump_patches_jpeg_quality", str(patch_quality)]
    if coords_workers > 1:
        # TRIDENT shards the slides round-robin over its --gpus entries and runs
        # one process per entry. Nothing in the coords pass touches the GPU --
        # it reads regions, writes the coords h5 and encodes the patch images --
        # so the workers are CPU ones (-1), which also skips a CUDA init each.
        coords += ["--gpus"] + ["-1"] * coords_workers
    return [seg, coords] if segment else [coords]


def seg_artifacts(job_dir, rel_path):
    """The two files TRIDENT's seg pass writes for a slide: the contour jpg it
    checks to decide the slide is already segmented, and the tissue mask the
    coords pass tiles against."""
    stem = os.path.splitext(os.path.basename(rel_path))[0]
    return (
        os.path.join(job_dir, "contours", f"{stem}.jpg"),
        os.path.join(job_dir, "contours_geojson", f"{stem}.geojson"),
    )


def seed_segmentation(rel_paths, src_job_dir, dst_job_dir):
    """Copy a chunk's existing segmentation from the job dir into its local one.

    TRIDENT decides both "already segmented, skip" and "which mask to tile
    against" by looking inside its --job_dir. Staging the output means it is
    handed an empty one, so without this it would re-segment slides that were
    segmented long ago -- and write the new masks over the old ones. Seeding
    restores the behaviour the mounted job dir gave for free.

    A slide is seeded only if both files are there: a contour jpg without a mask
    would make the seg pass skip the slide and leave the coords pass nothing to
    tile. Returns the paths written, which the caller drops before the chunk is
    copied back, since they are unchanged and already in the job dir.
    """
    seeded = []
    for rel in rel_paths:
        sources = seg_artifacts(src_job_dir, rel)
        if not all(os.path.exists(path) for path in sources):
            continue
        for src, dst in zip(sources, seg_artifacts(dst_job_dir, rel)):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            seeded.append(dst)
    return seeded


def drop_visualization(out_dir, coords_subdir):
    """Delete the patch-grid overlay thumbnails TRIDENT wrote for this job dir.

    TRIDENT always draws one jpg per slide (its run_patching_job takes
    visualize=True and run_batch_of_slides.py exposes no flag for it), and the
    vendored TRIDENT checkout is untracked, so --no-visualize reclaims the
    space here rather than by patching TRIDENT on every machine.
    """
    shutil.rmtree(
        os.path.join(out_dir, coords_subdir, "visualization"), ignore_errors=True
    )


# What each staged chunk carries through nas_staging into tile_chunk():
# `csv_rel` names the CSV it came from, `out_dir` is that CSV's job dir, and
# `index` is the chunk's position within the CSV (used to name its TRIDENT list).
ChunkInfo = namedtuple("ChunkInfo", "csv_rel out_dir index")


def resolve_all(csv_paths, csv_dir, job_dir, root, flat=False):
    """Resolve every CSV against the registry, print the per-CSV report, and
    return [(csv_rel, out_dir, found)] for the CSVs with slides on disk."""
    results = []
    for csv_path in csv_paths:
        found, missing = resolve_slides(csv_path, root)
        out_dir = job_dir_for(csv_path, csv_dir, job_dir, flat)
        csv_rel = os.path.relpath(csv_path, csv_dir)
        print(
            f"\n{csv_rel}: {len(found)} slides found, {len(missing)} missing "
            f"-> {out_dir}"
        )
        for slide in missing:
            reason = (
                "no year prefix in the slide name"
                if slide.startswith("?/")
                else "in no collection, under any extension"
            )
            print(f"  missing: {slide} ({reason})")
        if not found and not missing:
            print(
                f"  no slide names read -- does it have a "
                f"{' or '.join(NAME_COLUMNS)} column, comma-separated? Skipping"
            )
            continue
        if not found:
            print("  no slides on disk, skipping")
            continue
        results.append((csv_rel, out_dir, found))
    return results




def run_direct(results, root, run, tiling_kwargs):
    """Tile each CSV in one shot, pointing TRIDENT straight at the registry.

    Used for dry runs and --no_staging; `run` gates whether the commands are
    actually executed or only printed.
    """
    visualize = tiling_kwargs.pop("visualize", True)
    coords_subdir = coords_dir_name(
        tiling_kwargs["mag"], tiling_kwargs["patch_size"], tiling_kwargs["overlap"]
    )
    env = child_env()
    for _csv_rel, out_dir, found in results:
        list_csv = write_custom_list(found, os.path.join(out_dir, "slide_list.csv"))
        for command in tiling_commands(list_csv, out_dir, root, **tiling_kwargs):
            print("  " + format_command(command))
            if run:
                subprocess.run(command, check=True, env=env)
        if run and not visualize:
            drop_visualization(out_dir, coords_subdir)


def already_tiled(rel_path, out_dir, coords_subdir):
    """True if this slide's patch-coords .h5 already exists under out_dir, i.e.
    it was tiled on an earlier run and TRIDENT would only skip it again."""
    stem = os.path.splitext(os.path.basename(rel_path))[0]
    return os.path.exists(
        os.path.join(out_dir, coords_subdir, "patches", f"{stem}_patches.h5")
    )


def record_failed_slides(failed_log, csv_rel, rel_paths):
    """Append the failed slides to failed_log as `{csv_rel}\\t{rel_path}` lines.

    A zero-tissue slide still writes an (empty) _patches.h5, so a slide left
    without one after a --skip_errors run genuinely errored -- that absence is
    what marks it failed here.
    """
    os.makedirs(os.path.dirname(os.path.abspath(failed_log)), exist_ok=True)
    with open(failed_log, "a", encoding="utf-8") as f:
        for rel in rel_paths:
            f.write(f"{csv_rel}\t{rel}\n")


def run_pipeline(
    results,
    root,
    staging_dir,
    chunk_size,
    prefetch,
    retries,
    retry_wait,
    min_free_gib,
    gpu_wait,
    failed_log,
    out_staging_dir,
    tiling_kwargs,
):
    """Tile every resolved slide, staging chunks on local disk off the NAS.

    A background thread copies the next chunk into its own staging subdir while
    the current chunk is tiled from local disk; each chunk is deleted once its
    slides are done. The ready queue's bound keeps at most `prefetch` chunks
    staged ahead of the one being tiled, capping local disk use.

    With `out_staging_dir`, TRIDENT writes into a subdir of it and a second
    background thread copies the finished chunk into its job dir, so the tiles
    travel to a mounted job_dir while the next chunk is already being tiled
    rather than between chunks. One finished chunk waits to be copied at a time,
    so that dir holds at most two chunks' worth of tiles. Passing None writes
    straight to the job dir instead.

    Slides already tiled on an earlier run (their patch-coords .h5 is on disk)
    are dropped up front, so a resumed run never copies them from the NAS just
    for TRIDENT to skip them.

    An individual slide that errors is skipped by TRIDENT (via --skip_errors)
    and its name written to failed_log, while the rest of the chunk is still
    tiled. A chunk that fails outright (e.g. a whole-process crash that
    --skip_errors cannot catch, like a transient shared-GPU OOM) is retried in
    place, then skipped rather than aborting the whole run; such chunks are
    reported at the end and the run exits non-zero so a re-run can mop them up
    (finished slides are skipped by TRIDENT's own resume).
    """
    visualize = tiling_kwargs.pop("visualize", True)
    coords_subdir = coords_dir_name(
        tiling_kwargs["mag"], tiling_kwargs["patch_size"], tiling_kwargs["overlap"]
    )
    # Chunks are numbered from 0 on every run, so two runs sharing a staging dir
    # would copy over each other's slides mid-read -- a half-written WSI still
    # opens, and segments to nothing. Give each run its own subdir instead.
    run_tag = f"run_{os.getpid()}"
    staging_dir = os.path.join(staging_dir, run_tag)
    print(f"\nStaging slides in {staging_dir}")
    if out_staging_dir:
        out_staging_dir = os.path.join(out_staging_dir, run_tag)
        print(f"Tiling into {out_staging_dir}, copied to the job dir as chunks finish")
    reuse_seg = not tiling_kwargs.get("segment", True)
    units = []
    skipped = 0
    unsegmented = 0
    for csv_rel, out_dir, found in results:
        pending = [
            rel for rel in found if not already_tiled(rel, out_dir, coords_subdir)
        ]
        skipped += len(found) - len(pending)
        if reuse_seg:
            # No mask, nothing for the coords pass to tile against: TRIDENT
            # would stage the slide only to skip it as geojson_not_found.
            segmented = [
                rel for rel in pending if os.path.exists(seg_artifacts(out_dir, rel)[1])
            ]
            unsegmented += len(pending) - len(segmented)
            pending = segmented
        for index, chunk in enumerate(chunked(pending, chunk_size)):
            units.append(
                StagedUnit(
                    seq=len(units),
                    label=f"{csv_rel} chunk {index}",
                    rel_paths=chunk,
                    payload=ChunkInfo(csv_rel, out_dir, index),
                )
            )
    if skipped:
        print(f"\nAlready tiled on a previous run, not re-copying: {skipped} slides.")
    if unsegmented:
        print(
            f"No tissue mask in the job dir, not tiling: {unsegmented} slides. "
            f"Drop --reuse_segmentation to segment them."
        )

    # Start each run with a fresh failed-slides log; resume re-attempts the
    # slides listed here (they still lack a .h5), so a stale list would mislead.
    if os.path.exists(failed_log):
        os.remove(failed_log)

    env = child_env()
    gpu = tiling_kwargs["gpus"]  # index the preflight gate polls; < 0 means CPU
    writeback = Writeback() if out_staging_dir else None

    def tile_chunk(unit, staged_dir):
        """Tile one staged chunk: seg then coords, against the local copy."""
        info = unit.payload
        # Tile into a local job dir and let the writeback thread copy it to
        # info.out_dir afterwards. TRIDENT sees an empty dir either way, so it
        # redoes nothing: slides tiled by an earlier run were dropped above.
        out_dir = (
            os.path.join(out_staging_dir, f"out_{unit.seq}")
            if writeback
            else info.out_dir
        )
        list_csv = write_custom_list(
            unit.rel_paths,
            os.path.join(out_dir, f"slide_list_{info.index:04d}.csv"),
        )
        corrupt = verify_staged(unit.rel_paths, root, staged_dir)
        if corrupt:
            print(
                f"  {unit.label}: {len(corrupt)} staged slide(s) missing or "
                f"truncated in {staged_dir} -- is the disk full, or another run "
                f"using this staging dir? Skipping the chunk."
            )
            return ChunkResult(ok=False, failed_slides=[])
        # Always seed, not just with --reuse_segmentation: it is what stops a
        # re-run from re-segmenting slides the job dir already has masks for.
        seeded = (
            seed_segmentation(unit.rel_paths, info.out_dir, out_dir)
            if writeback
            else []
        )
        if gpu >= 0 and not reuse_seg:  # only the seg pass uses the GPU
            wait_for_gpu(gpu, min_free_gib, gpu_wait)

        def hand_over():
            """Ship whatever this chunk produced to its job dir."""
            for mask in seeded:  # unchanged, and already in info.out_dir
                os.remove(mask)
            if writeback:
                writeback.submit(out_dir, info.out_dir, unit.label)

        for command in tiling_commands(list_csv, out_dir, staged_dir, **tiling_kwargs):
            print("    " + format_command(command))
            if not run_with_retries(command, env, retries, retry_wait):
                print(f"  {unit.label}: giving up, leaving its slides for a re-run")
                # Keep the partial output: what the chunk did finish still
                # counts on a re-run, as it would without output staging.
                hand_over()
                return ChunkResult(ok=False, failed_slides=[])
        if not visualize:
            drop_visualization(out_dir, coords_subdir)
        # The chunk ran to completion; any slide still without its .h5 was
        # skipped by --skip_errors. Log it, keep the rest. This reads the local
        # job dir, before the writeback thread has copied it out.
        errored = [
            rel
            for rel in unit.rel_paths
            if not already_tiled(rel, out_dir, coords_subdir)
        ]
        hand_over()
        if errored:
            record_failed_slides(failed_log, info.csv_rel, errored)
            print(
                f"  {unit.label}: {len(errored)} slide(s) failed and were "
                f"skipped, logged to {failed_log}"
            )
        return ChunkResult(ok=True, failed_slides=errored)

    try:
        outcome = stage_and_process(units, root, staging_dir, prefetch, tile_chunk)
    finally:
        # On Ctrl-C too: a chunk that finished tiling but is still queued for
        # copying has already cost its GPU time, so ship it before leaving.
        if writeback:
            print("\nWaiting for the last chunks' tiles to reach the job dir...")
            writeback_failed = writeback.close()

    # A chunk whose tiles never reached the job dir is a failed chunk: its
    # slides have no .h5 there, so a re-run picks them up again.
    failed_chunks = list(outcome.failed_chunks)
    if writeback:
        failed_chunks += [
            label for label in writeback_failed if label not in failed_chunks
        ]

    if outcome.failed_slides:
        print(
            f"\n{len(outcome.failed_slides)} slide(s) failed and were skipped; "
            f"see {failed_log}"
        )
    for scratch in (staging_dir, out_staging_dir):
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)

    if failed_chunks:
        print(
            f"\n{len(failed_chunks)} chunk(s) failed: {', '.join(failed_chunks)}"
        )
        print("Re-run the same command to retry them (finished slides are skipped).")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "csv_dir", help="folder of subfolders containing slide-list CSVs"
    )
    parser.add_argument(
        "--job_dir",
        required=True,
        help="TRIDENT output root; the csv_dir " "tree is mirrored underneath it",
    )
    parser.add_argument(
        "--flat_job_dir",
        action="store_true",
        help="write straight into --job_dir instead of a per-CSV subdir, e.g. "
        "to reuse masks a plain TRIDENT run left in <job_dir>/contours_geojson. "
        "Only allowed when csv_dir holds a single CSV.",
    )
    parser.add_argument(
        "--root", default=REGISTRY_ROOT, help="registry root (TRIDENT --wsi_dir)"
    )
    parser.add_argument("--mag", type=float, default=20)
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--segmenter", default="hest")
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument(
        "--min_tissue_proportion",
        type=float,
        default=MIN_TISSUE_PROPORTION,
        help="minimum proportion of a patch under tissue to keep it, 0.0-1.0 "
        f"(default: {MIN_TISSUE_PROPORTION}); 0 keeps every patch",
    )
    parser.add_argument(
        "--dump_patches",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also write the patch images to disk, not just their coordinates "
        "(default: on; --no-dump_patches for coordinates only)",
    )
    parser.add_argument(
        "--coords_workers",
        type=int,
        default=1,
        help="processes tiling a chunk in parallel (default: 1). The coords "
        "pass is CPU work -- reading regions and encoding the patch images -- "
        "and one worker uses one core, so on a many-core box this is the knob "
        "that matters, especially with --reuse_segmentation, where the GPU "
        "pass is skipped entirely. Keep it under the core count; each worker "
        "opens its own slides.",
    )
    parser.add_argument(
        "--patch_format",
        choices=("png", "jpg"),
        help="format for the dumped patch images (TRIDENT's default: png). "
        "jpg encodes several times faster and writes far smaller files, which "
        "also shortens the copy back to --job_dir; png is lossless",
    )
    parser.add_argument(
        "--patch_quality",
        type=int,
        help="JPEG quality for --patch_format jpg, 1-100 (TRIDENT's default: 90)",
    )
    parser.add_argument(
        "--reuse_segmentation",
        action="store_true",
        help="drop the segmentation pass entirely and tile against the tissue "
        "masks an earlier run left in --job_dir; use it to tile slides at a "
        "second --mag without segmenting them again, saving the model load and "
        "a pass over every slide. Slides with no mask there are reported and "
        "left alone. Without this, existing masks are still reused -- TRIDENT "
        "skips a slide whose contour jpg is in the job dir -- but the seg pass "
        "still runs.",
    )
    parser.add_argument(
        "--visualize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep the per-slide patch-grid overlay thumbnails TRIDENT writes "
        "to <job_dir>/<coords_dir>/visualization (default: on; --no-visualize "
        "deletes that dir after each chunk, saving a jpg per slide). TRIDENT "
        "always draws them, so this reclaims the space rather than skipping "
        "the work.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="run TRIDENT (default: print the commands and exit)",
    )
    parser.add_argument(
        "--staging_dir",
        help="local scratch dir; slides are copied here in chunks before tiling "
        "and deleted after, keeping the slow NAS off the tiling path. Required "
        "with --run unless --no_staging is given.",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=8,
        help="slides copied and tiled per chunk (default: 8). Larger amortizes "
        "TRIDENT's per-run model loading but uses more local disk.",
    )
    parser.add_argument(
        "--prefetch",
        type=int,
        default=1,
        help="chunks staged ahead of the one being tiled (default: 1); local "
        "disk holds up to prefetch + 2 chunks of slides at the peak (staged "
        "ahead, being tiled, and the one being copied in).",
    )
    parser.add_argument(
        "--output_staging",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="write each chunk's tiles to local disk and copy them into "
        "--job_dir on a background thread (default: on; ignored with "
        "--no_staging), keeping a mounted job_dir off the tiling path at the "
        "cost of holding up to two chunks' tiles locally; --no-output_staging "
        "writes straight to job_dir",
    )
    parser.add_argument(
        "--output_staging_dir",
        help="where to write those tiles before they are copied to --job_dir "
        "(default: --staging_dir); point it at a different local disk to keep "
        "the finished tiles from competing with the staged slides for space",
    )
    parser.add_argument(
        "--no_staging",
        action="store_true",
        help="read slides straight from the registry instead of staging them "
        "locally (the old, NAS-bound behavior)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="times to retry a chunk that fails, e.g. on a transient shared-GPU "
        "OOM, before skipping it (default: 1); a retry reuses the staged slides "
        "and skips ones already finished",
    )
    parser.add_argument(
        "--retry_wait",
        type=int,
        default=20,
        help="seconds to wait before retrying a failed chunk (default: 20), "
        "giving transient GPU contention time to clear",
    )
    parser.add_argument(
        "--seg_batch_size",
        type=int,
        default=None,
        help="TRIDENT segmentation batch size (default: TRIDENT's own, 64); "
        "lower it to shrink the GPU footprint on a busy shared card",
    )
    parser.add_argument(
        "--min_free_gib",
        type=float,
        default=4.0,
        help="before tiling a chunk, wait until the GPU has at least this many "
        "GiB free (default: 4.0), so a chunk never launches into a momentarily-"
        "full shared vGPU; 0 disables the wait",
    )
    parser.add_argument(
        "--gpu_wait",
        type=int,
        default=600,
        help="max seconds to wait for the GPU to free up before tiling a chunk "
        "(default: 600); after this it proceeds anyway",
    )
    parser.add_argument(
        "--skip_errors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip a slide that errors and keep tiling the rest of its chunk, "
        "logging the failed slide names (default: on; --no-skip_errors stops "
        "the chunk on the first slide error)",
    )
    parser.add_argument(
        "--clear_dead_locks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="clear orphaned TRIDENT .lock files from earlier crashed/OOM'd "
        "runs before tiling (default: on); without this, slides left locked by "
        "a dead run are skipped forever and yield only .jpg.lock files",
    )
    parser.add_argument(
        "--failed_log",
        help="file to append failed slide names to, as `csv\\tslide` lines "
        "(default: <job_dir>/failed_slides.txt); rewritten fresh each run",
    )
    args = parser.parse_args()

    if args.run and not args.no_staging and not args.staging_dir:
        parser.error(
            "--run needs --staging_dir (or pass --no_staging to read the "
            "registry directly)"
        )
    if args.chunk_size < 1:
        parser.error("--chunk_size must be at least 1")
    if args.coords_workers < 1:
        parser.error("--coords_workers must be at least 1")
    if args.patch_quality is not None and args.patch_format != "jpg":
        parser.error("--patch_quality only applies to --patch_format jpg")
    if args.output_staging_dir and not args.output_staging:
        parser.error("--output_staging_dir conflicts with --no-output_staging")

    csv_paths = find_csvs(args.csv_dir)
    if not csv_paths:
        parser.error(f"no CSVs found under {args.csv_dir}")

    if args.flat_job_dir and len(csv_paths) > 1:
        parser.error(
            f"--flat_job_dir needs exactly one CSV under {args.csv_dir}, found "
            f"{len(csv_paths)}; their slide lists would overwrite each other"
        )

    results = resolve_all(
        csv_paths, args.csv_dir, args.job_dir, args.root, args.flat_job_dir
    )
    total_found = sum(len(found) for _, _, found in results)
    if not total_found:
        parser.error(
            f"no slides resolved under {args.root} -- see the per-CSV report "
            f"above (no slide names read, or the registry not mounted?)"
        )

    tiling_kwargs = dict(
        mag=args.mag,
        patch_size=args.patch_size,
        overlap=args.overlap,
        segmenter=args.segmenter,
        gpus=args.gpus,
        min_tissue_proportion=args.min_tissue_proportion,
        segment=not args.reuse_segmentation,
        coords_workers=args.coords_workers,
        patch_format=args.patch_format,
        patch_quality=args.patch_quality,
        dump_patches=args.dump_patches,
        visualize=args.visualize,
        seg_batch_size=args.seg_batch_size,
        skip_errors=args.skip_errors,
        clear_dead_locks=args.clear_dead_locks,
    )

    if args.run and not args.no_staging:
        failed_log = args.failed_log or os.path.join(args.job_dir, "failed_slides.txt")
        run_pipeline(
            results,
            args.root,
            args.staging_dir,
            args.chunk_size,
            args.prefetch,
            args.retries,
            args.retry_wait,
            args.min_free_gib,
            args.gpu_wait,
            failed_log,
            (args.output_staging_dir or args.staging_dir)
            if args.output_staging
            else None,
            tiling_kwargs,
        )
    else:
        run_direct(results, args.root, args.run, tiling_kwargs)


if __name__ == "__main__":
    main()
