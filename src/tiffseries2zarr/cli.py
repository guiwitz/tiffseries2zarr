"""Command-line interface ``t2z`` with one subcommand per conversion function."""

import argparse
import json

from . import __version__, liveconvert
from .convert import (
    COMPRESSIONS,
    DEFAULT_METADATA,
    DEFAULT_PATTERN,
    DEFAULT_TIME_KEY,
    GROUP_BY,
    convert_folder_to_zarr,
)
from .writer import consolidate_to_shards


def _parse_meta(item):
    """Parse ``KEY=VALUE`` into a metadata override, casting VALUE to the key's type."""
    key, sep, value = item.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {item!r}")
    if key not in DEFAULT_METADATA:
        raise argparse.ArgumentTypeError(
            f"unknown metadata key {key!r}; valid keys: {', '.join(DEFAULT_METADATA)}"
        )
    if key == "channels":
        return key, value.split(",")
    for cast in (int, float):
        try:
            return key, cast(value)
        except ValueError:
            pass
    return key, value


def _add_storage_args(group):
    group.add_argument(
        "--shard-size-gb",
        type=float,
        default=None,
        help="Approximate maximum shard size in GB. Default: all time points in one shard.",
    )
    group.add_argument("--compression", choices=COMPRESSIONS, default="auto", help="Compression codec.")
    group.add_argument("--compression-level", type=int, default=None, help="Codec level (codec default if omitted).")


def _run_convert_folder(args):
    if args["metadata_overrides"] is not None:
        args["metadata_overrides"] = dict(args["metadata_overrides"])
    convert_folder_to_zarr(**args)


def _add_convert_folder(subparsers):
    p = subparsers.add_parser(
        "convert-folder",
        help="Convert a folder of TIFF series to OME-Zarr.",
        description="Convert every series of TIFFs in a folder into one sharded OME-Zarr each.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.set_defaults(func=_run_convert_folder)
    p.add_argument("input_dir", help="Folder containing the TIFF files.")
    p.add_argument("output_dir", help="Folder in which the .zarr stores are written.")

    out = p.add_argument_group("output")
    out.add_argument(
        "--group-by",
        choices=GROUP_BY,
        default="series",
        help="'series': one store per series (position) with a time axis; "
        "'time': one store per time point with all positions along a 'p' axis.",
    )
    out.add_argument("--output-prefix", default="", help="Prefix of the output store names.")
    out.add_argument(
        "--output-name",
        default=None,
        help="Format string for store names using series fields and 'prefix', "
        "e.g. '{prefix}_pos{Point:03d}'.",
    )
    _add_storage_args(out)

    files = p.add_argument_group("file selection and grouping")
    pat = files.add_mutually_exclusive_group()
    pat.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help="Regex with named groups or template like 'Time{t}_Point{p}' / '{well:s}_t{t}'.",
    )
    pat.add_argument(
        "--no-pattern",
        dest="pattern",
        action="store_const",
        const=None,
        help="Treat all files as one series ordered by natural file-name sort.",
    )
    files.add_argument("--time-key", default=DEFAULT_TIME_KEY, help="Pattern field ordering frames in time.")
    files.add_argument("--channel-key", default=None, help="Pattern field of per-channel files.")
    files.add_argument("--z-key", default=None, help="Pattern field of per-z-plane files (implies --volumetric).")
    files.add_argument("--glob", default="*.tif*", help="Glob selecting the input files.")
    files.add_argument("--recursive", action="store_true", help="Search subfolders.")
    files.add_argument("--skip-unmatched", action="store_true", help="Ignore files not matching the pattern.")

    img = p.add_argument_group("image layout and metadata")
    img.add_argument("--volumetric", action="store_true", help="Write TCZYX stores.")
    img.add_argument(
        "--meta",
        dest="metadata_overrides",
        metavar="KEY=VALUE",
        type=_parse_meta,
        action="append",
        default=None,
        help="Override parsed metadata (repeatable), e.g. --meta physical_size_x=0.65. "
        f"Keys: {', '.join(DEFAULT_METADATA)}. 'channels' takes a comma-separated list.",
    )


def _add_consolidate(subparsers):
    p = subparsers.add_parser(
        "consolidate",
        help="Rewrite a one-chunk-per-plane OME-Zarr with large shards.",
        description="Copy an OME-Zarr (e.g. filled plane by plane) into a new store with "
        "one YX plane per chunk and consecutive time points grouped into shards.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.set_defaults(func=lambda args: consolidate_to_shards(**args))
    p.add_argument("input_path", help="Source OME-Zarr store.")
    p.add_argument("output_path", help="Destination OME-Zarr store (overwritten if it exists).")
    _add_storage_args(p.add_argument_group("output"))


def _run_state_create(args):
    state_path, overwrite = args.pop("state_path"), args.pop("overwrite")
    if args["metadata_overrides"] is not None:
        args["metadata_overrides"] = dict(args["metadata_overrides"])
    liveconvert.init_state(state_path, args, overwrite=overwrite)
    print(liveconvert.summarize_state(state_path))


def _run_state_display(args):
    if args["json"]:
        print(json.dumps(liveconvert.load_state(args["state_path"]), indent=2))
    else:
        print(liveconvert.summarize_state(args["state_path"]))


def _add_state(subparsers):
    p = subparsers.add_parser(
        "state",
        help="Create or display the state JSON used by 'watch'.",
        description="Manage the state JSON of a live conversion (see 'watch').",
    )
    state_sub = p.add_subparsers(dest="state_command", required=True, metavar="SUBCOMMAND")

    c = state_sub.add_parser(
        "create",
        help="Create the state JSON (liveconvert.init_state).",
        description="Create the state JSON holding the live-conversion configuration. "
        "An existing JSON with the same configuration is kept as is.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.set_defaults(func=_run_state_create)
    c.add_argument("state_path", help="State JSON to create.")
    c.add_argument("input_dir", help="Watched folder of TIFF files.")
    c.add_argument("output_dir", help="Folder in which the .zarr stores are written.")
    c.add_argument("--overwrite", action="store_true", help="Replace an existing state JSON.")

    defaults = liveconvert.DEFAULT_CONFIG
    shards = c.add_argument_group("shards and storage").add_mutually_exclusive_group(required=True)
    shards.add_argument("--timepoints-per-shard", type=int, help="Number of time points per shard.")
    shards.add_argument("--shard-size-gb", type=float,
                        help="Approximate shard size in GB, converted into time points per shard.")
    out = c.add_argument_group("output")
    out.add_argument("--compression", choices=COMPRESSIONS, default=defaults["compression"],
                     help="Compression codec.")
    out.add_argument("--compression-level", type=int, default=None, help="Codec level (codec default if omitted).")
    out.add_argument("--output-prefix", default=defaults["output_prefix"], help="Prefix of the output store names.")
    out.add_argument("--output-name", default=None,
                     help="Format string for store names using series fields and 'prefix'.")

    files = c.add_argument_group("file selection and grouping")
    files.add_argument("--pattern", default=defaults["pattern"],
                       help="Regex with named groups or template like 'Time{t}_Point{p}'.")
    files.add_argument("--time-key", default=defaults["time_key"], help="Pattern field ordering frames in time.")
    files.add_argument("--glob", default=defaults["glob"], help="Glob selecting the input files.")

    img = c.add_argument_group("image layout and metadata")
    img.add_argument("--volumetric", action="store_true", help="Write TCZYX stores.")
    img.add_argument("--meta", dest="metadata_overrides", metavar="KEY=VALUE", type=_parse_meta,
                     action="append", default=None,
                     help="Override parsed metadata (repeatable), e.g. --meta physical_size_x=0.65.")

    timing = c.add_argument_group("timing")
    timing.add_argument("--settle-seconds", type=float, default=defaults["settle_seconds"],
                        help="Skip files modified more recently than this (still being written).")
    timing.add_argument("--finalize-after-s", type=float, default=None,
                        help="Finalize a series once no new file appeared for this many seconds.")
    timing.add_argument("--interval-s", type=float, default=None,
                        help="Default interval between iterations of 'watch'.")

    d = state_sub.add_parser(
        "display",
        help="Show the configuration and progress of a state JSON.",
        description="Show the configuration, the series and the shards written so far.",
    )
    d.set_defaults(func=_run_state_display)
    d.add_argument("state_path", help="State JSON to display.")
    d.add_argument("--json", action="store_true", help="Print the raw JSON instead of a summary.")


def _run_watch(args):
    interval_s = args["interval_s"]
    if interval_s is None:
        interval_s = liveconvert.load_state(args["state_path"])["config"].get("interval_s")
    if interval_s is None:
        raise SystemExit("t2z watch: no --interval-s given and no 'interval_s' in the state config")
    liveconvert.run_every(args["state_path"], interval_s, n_iterations=args["n_iterations"])


def _add_watch(subparsers):
    p = subparsers.add_parser(
        "watch",
        help="Append shards to OME-Zarr stores while TIFFs arrive.",
        description="Run liveconvert.process_once every --interval-s seconds on a state JSON "
        "created with liveconvert.init_state. Stops with Ctrl+C, after --n-iterations, or once "
        "all series are finalized when 'finalize_after_s' is set in the state config.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.set_defaults(func=_run_watch)
    p.add_argument("state_path", help="State JSON created with liveconvert.init_state.")
    p.add_argument(
        "--interval-s",
        type=float,
        default=None,
        help="Seconds between iterations. Default: 'interval_s' of the state config.",
    )
    p.add_argument("--n-iterations", type=int, default=None, help="Stop after this many iterations.")


def build_parser():
    p = argparse.ArgumentParser(
        prog="t2z",
        description="Convert TIFF series to OME-Zarr with optimized chunking and sharding.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
    _add_convert_folder(subparsers)
    _add_consolidate(subparsers)
    _add_watch(subparsers)
    _add_state(subparsers)
    return p


def main(argv=None):
    args = vars(build_parser().parse_args(argv))
    del args["command"]
    args.pop("state_command", None)
    args.pop("func")(args)


if __name__ == "__main__":
    main()
