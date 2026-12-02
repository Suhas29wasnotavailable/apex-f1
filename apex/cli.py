"""Command-line entry point.

Kept deliberately thin: commands resolve configuration and delegate. Each phase adds its own
sub-command alongside a Makefile target.
"""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path

import polars as pl
import typer

from apex import __version__
from apex.calibrate.dataset import training_laps
from apex.calibrate.exclusions import clean_laps
from apex.calibrate.params import ParameterSet, calibrate, params_path, schema_path, write_schema
from apex.calibrate.report import render_report
from apex.config import PROJECT_ROOT, AppSettings, get_settings
from apex.data import SessionRecord, ingest_seasons, load_laps, manifest_frame
from apex.data.schema import event_slug
from apex.data.sources import RateLimitError
from apex.eval import validate_holdout
from apex.sim import RaceSimulator, ReactiveRules, from_grid
from apex.sim.scenario import AnchorMode
from apex.viz import load_track, replay_payload, write_page
from apex.viz.page import season_payload
from apex.viz.track import track_path

app = typer.Typer(add_completion=False, no_args_is_help=True, help="APEX -- F1 race digital twin.")

_MIN_RACE_LAPS = 2
"""Below this there is no race to replay, only a start and a finish."""


def _table(frame: pl.DataFrame) -> str:
    """Render a frame in full: a truncated diagnostic is a misleading diagnostic."""
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, tbl_hide_dataframe_shape=True):
        return str(frame)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def config(paths: bool = typer.Option(False, help="Include machine-specific paths.")) -> None:
    """Print the resolved configuration and its provenance hash."""
    settings: AppSettings = get_settings()
    payload = (
        settings.model_dump(mode="json")
        if paths
        else settings.model_dump(mode="json", exclude={"paths"})
    )
    typer.echo(json.dumps({"config_hash": settings.config_hash(), **payload}, indent=2))


@app.command()
def seed() -> None:
    """Print the master seed and the run identifier it implies."""
    settings = get_settings()
    bundle = settings.seeds()
    typer.echo(f"master_seed={bundle.master_seed} run_id={bundle.run_id}")


@app.command()
def ingest(
    season: list[int] = typer.Option(  # noqa: B008 - typer reads defaults at decoration time
        None, "--season", help="Season to ingest. Repeatable. Defaults to every configured season."
    ),
    event: list[str] = typer.Option(  # noqa: B008
        None, "--event", help="Event name to ingest. Repeatable. Defaults to the whole calendar."
    ),
    pilot: bool = typer.Option(False, help="Restrict to the configured pilot events."),
    force: bool = typer.Option(False, help="Re-fetch and rewrite races already on disk."),
) -> None:
    """Download race sessions and write canonical lap tables.

    Safe to interrupt and re-run: races already stored under the current schema are skipped.
    """
    settings = get_settings()
    seasons = tuple(season) if season else settings.data.all_seasons
    events = tuple(event) if event else (settings.data.pilot_events if pilot else None)

    def report(record: SessionRecord) -> None:
        state = "dry" if record.is_dry else "WET (excluded from calibration)"
        typer.echo(f"  {record.key}  {record.n_laps:>5} laps  {record.n_drivers:>2} cars  {state}")

    typer.echo(
        f"Ingesting seasons {list(seasons)}" + (f", events {list(events)}" if events else "")
    )
    try:
        records = ingest_seasons(seasons, settings, events=events, force=force, on_progress=report)
    except RateLimitError as limit:
        stored = manifest_frame(settings)
        typer.echo(f"\nTiming API rate limit reached ({limit}).")
        typer.echo(
            f"{stored.height} races are on disk and nothing was lost. "
            "Re-run the same command once the quota resets to continue where this stopped."
        )
        raise typer.Exit(code=75) from limit  # EX_TEMPFAIL: retry later, nothing is wrong

    dry = sum(1 for record in records if record.is_dry)
    typer.echo(f"{len(records)} races ingested this run, {dry} dry.")


@app.command()
def races() -> None:
    """List the ingested races and their dry/wet classification.

    Wet races are stored and listed, not hidden: which races the calibration cannot use is part
    of the result, and a reader should be able to count them.
    """
    frame = manifest_frame(get_settings())
    if frame.height == 0:
        typer.echo("No races ingested yet. Run `apex ingest --pilot` to start.")
        raise typer.Exit(code=1)
    typer.echo(
        _table(frame.select("season", "round", "event", "circuit", "n_laps", "n_drivers", "is_dry"))
    )
    dry = int(frame["is_dry"].sum())
    typer.echo(f"{frame.height} races ingested, {dry} dry, {frame.height - dry} wet.")


@app.command()
def laps(
    season: list[int] = typer.Option(  # noqa: B008
        None, "--season", help="Restrict to these seasons. Defaults to the training seasons."
    ),
    wet: bool = typer.Option(False, help="Include races classified wet."),
) -> None:
    """Report what the exclusion rules keep, and what they cost.

    This is the diagnostic that has to be read before any fitted number is believed: it shows how
    many real laps each rule removed and how many survive per compound.
    """
    settings = get_settings()
    seasons = tuple(season) if season else settings.data.train_seasons
    frame = load_laps(settings, seasons=seasons, dry_only=not wet)
    if frame.height == 0:
        typer.echo(f"No ingested laps for seasons {list(seasons)}. Run `apex ingest` first.")
        raise typer.Exit(code=1)

    report = clean_laps(frame, settings)
    races_seen = frame.select("season", "round").unique().height
    typer.echo(f"{races_seen} races, seasons {list(seasons)}")
    typer.echo(_table(report.diagnostics))
    typer.echo(f"retained {report.retained_fraction:.1%} of laps")
    typer.echo(
        _table(
            report.laps.group_by("compound")
            .agg(
                pl.len().alias("laps"),
                pl.col("lap_time_s").median().round(3).alias("median_s"),
                pl.n_unique("circuit").alias("circuits"),
            )
            .sort("compound")
        )
    )


@app.command(name="calibrate")
def calibrate_command(
    report: bool = typer.Option(True, help="Also write the human-readable calibration report."),
) -> None:
    """Fit every simulator parameter from the training seasons and write `params/params.json`.

    The training seasons are the only source. A number in that file that came from a holdout race
    would invalidate every metric this project publishes, so the split is enforced here, by the
    loader, rather than trusted downstream.
    """
    settings = get_settings()
    data = training_laps(settings)
    typer.echo(
        f"Fitting from {data.n_races} dry races at {data.n_circuits} circuits, "
        f"seasons {list(settings.data.train_seasons)}."
    )

    params = calibrate(settings, data)
    destination = params_path(settings)
    params.write(destination)
    write_schema(settings)

    typer.echo(_table(params.diagnostics_frame()))
    typer.echo(f"\nWrote {destination} and {schema_path(settings)}")

    if report:
        report_path = settings.paths.figures.parent / "calibration_report.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(params), encoding="utf-8")
        typer.echo(f"Wrote {report_path}")


@app.command()
def params() -> None:
    """Summarise the fitted parameters currently on disk."""
    settings = get_settings()
    path = params_path(settings)
    if not path.is_file():
        typer.echo("No parameters fitted yet. Run `apex calibrate`.")
        raise typer.Exit(code=1)
    typer.echo(render_report(ParameterSet.read(path)))


@app.command()
def race(
    *,
    circuit: str = typer.Option(..., help="Circuit to race at, as the parameter file names it."),
    laps: int = typer.Option(..., help="Race distance."),
    season: int = typer.Option(
        2025, help="Season, used to place the pace level on the fitted trend."
    ),
    drivers: str = typer.Option(
        "VER,NOR,LEC,PIA,SAI,RUS,HAM,PER,ALO,STR", help="Starting grid, front to back."
    ),
    stops: int = typer.Option(1, help="Planned stops for the rule-based pit wall."),
    episode: int = typer.Option(
        0, help="Episode index; changes the race without changing the seed."
    ),
) -> None:
    """Simulate one race from a grid and print the result.

    Everything comes from `params/params.json`: the circuit's pace level, each car's pace from its
    grid slot, tyre degradation, pit loss, the safety-car hazard and the passing model.
    """
    settings = get_settings()
    path = params_path(settings)
    if not path.is_file():
        typer.echo("No parameters fitted yet. Run `apex calibrate`.")
        raise typer.Exit(code=1)

    parameters = ParameterSet.read(path)
    grid = [name.strip().upper() for name in drivers.split(",") if name.strip()]
    try:
        scenario = from_grid(
            parameters,
            circuit=circuit,
            season=season,
            total_laps=laps,
            grid=grid,
            settings=settings,
        )
    except KeyError:
        known = ", ".join(sorted(entry.circuit for entry in parameters.baseline.circuits))
        typer.echo(f"No baseline fitted for circuit {circuit!r}.\nFitted circuits: {known}")
        raise typer.Exit(code=1) from None

    simulator = RaceSimulator(parameters, settings)
    bundle = settings.seeds().derive("race").derive(circuit).episode(episode)
    trace = simulator.run(scenario, ReactiveRules(target_stops=stops), bundle)

    typer.echo(
        f"{circuit} {season}, {laps} laps -- reference lap "
        f"{scenario.anchor.reference_lap_s:.3f}s ({scenario.anchor.mode})"
    )
    if trace.safety_car_laps:
        typer.echo(f"Safety car: laps {list(trace.safety_car_laps)}")
    if trace.virtual_safety_car_laps:
        typer.echo(f"Virtual safety car: laps {list(trace.virtual_safety_car_laps)}")
    typer.echo(_table(trace.results_frame().drop("team")))
    typer.echo(f"run_id={trace.seed_run_id}")


@app.command()
def tracks(
    *,
    refresh: bool = typer.Option(False, help="Re-fetch geometry already on disk."),
) -> None:
    """Cache track geometry for every fitted circuit.

    Traced from real position telemetry, which is the only part of this project that needs the
    network after ingestion. Paid once per circuit: about 300 KB for the whole calendar.
    """
    settings = get_settings()
    path = params_path(settings)
    if not path.is_file():
        typer.echo("No parameters fitted yet. Run `apex calibrate`.")
        raise typer.Exit(code=1)

    names = sorted(entry.circuit for entry in ParameterSet.read(path).baseline.circuits)
    typer.echo(f"Tracing {len(names)} circuits.")
    built = failed = 0
    for name in names:
        if track_path(settings, name).is_file() and not refresh:
            continue
        try:
            geometry = load_track(name, settings=settings, refresh=refresh)
        except RuntimeError as error:
            typer.echo(f"  {name:24s} FAILED: {error}")
            failed += 1
            continue
        typer.echo(f"  {name:24s} {geometry.lap_distance_m:>7.0f} m   {geometry.season}")
        built += 1
    on_disk = sum(1 for name in names if track_path(settings, name).is_file())
    typer.echo(f"{built} traced this run, {failed} failed, {on_disk}/{len(names)} on disk.")


@app.command()
def replay(
    *,
    circuit: str = typer.Option(
        "", help="Circuit to race at. Repeat with commas for a page holding several."
    ),
    laps: int = typer.Option(0, help="Race distance. Ignored when several circuits are given."),
    season: int = typer.Option(
        2025, help="Season, used to place the pace level on the fitted trend."
    ),
    drivers: str = typer.Option(
        "VER,NOR,PIA,LEC,RUS,HAM,ANT,ALO,GAS,SAI,HUL,OCO,STR,TSU,ALB,LAW,BEA,COL,HAD,BOR",
        help="Starting grid, front to back.",
    ),
    stops: int = typer.Option(1, help="Planned stops for the rule-based pit wall."),
    episode: int = typer.Option(0, help="Episode index; a different race from the same grid."),
    out: Path | None = typer.Option(  # noqa: B008 - typer reads defaults at decoration time
        None, help="Where to write the page. Defaults to web/."
    ),
    track_season: int | None = typer.Option(
        None, help="Season to trace the track from. The latest ingested one by default."
    ),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page when written."),
) -> None:
    """Simulate one race or a whole calendar, and write a self-contained HTML replay to watch.

    With no circuit, every circuit that has cached geometry goes into one page with a picker. The
    track outlines come from real position telemetry; the races come from `params/params.json`.
    """
    settings = get_settings()
    path = params_path(settings)
    if not path.is_file():
        typer.echo("No parameters fitted yet. Run `apex calibrate`.")
        raise typer.Exit(code=1)

    parameters = ParameterSet.read(path)
    grid = [name.strip().upper() for name in drivers.split(",") if name.strip()]
    simulator = RaceSimulator(parameters, settings)

    wanted = [name.strip() for name in circuit.split(",") if name.strip()]
    plan = _replay_plan(parameters, settings, wanted, laps)
    if not plan:
        known = ", ".join(sorted(entry.circuit for entry in parameters.baseline.circuits))
        typer.echo(
            f"No circuit to replay. Run `apex tracks` to cache geometry first."
            f"\nFitted circuits: {known}"
        )
        raise typer.Exit(code=1)

    races = []
    for name, distance in plan:
        scenario = from_grid(
            parameters,
            circuit=name,
            season=season,
            total_laps=distance,
            grid=grid,
            settings=settings,
        )
        bundle = settings.seeds().derive("race").derive(name).episode(episode)
        trace = simulator.run(scenario, ReactiveRules(target_stops=stops), bundle)
        geometry = load_track(name, track_season, settings)
        races.append(
            replay_payload(trace, geometry, settings, title=f"{name} {season} · simulated")
        )
        typer.echo(f"  {name:24s} {distance:>3d} laps   {trace.winner.driver} wins")

    if len(races) == 1:
        stem = event_slug(plan[0][0])
        payload: dict[str, object] = races[0]
    else:
        stem = "season"
        payload = season_payload(races, title=f"APEX · simulated {season} season")

    destination = out or (PROJECT_ROOT / "web" / f"replay-{stem}.html")
    write_page(payload, destination)
    typer.echo(f"Wrote {destination} ({destination.stat().st_size // 1024} KB)")

    if open_browser:
        webbrowser.open(destination.resolve().as_uri())


def _replay_plan(
    parameters: ParameterSet,
    settings: AppSettings,
    wanted: list[str],
    laps: int,
) -> list[tuple[str, int]]:
    """Which circuits to race at, and over what distance.

    A distance is only supplied for a single named circuit. For a calendar it is read from the
    longest race actually run there, which is the distance that circuit's parameters describe.
    """
    if wanted and laps > 0 and len(wanted) == 1:
        return [(wanted[0], laps)]

    frame = load_laps(settings, dry_only=False)
    distances: dict[str, int] = {}
    if frame.height:
        grouped = frame.group_by("circuit").agg(pl.col("lap").max().alias("laps"))
        distances = {str(row["circuit"]): int(row["laps"]) for row in grouped.iter_rows(named=True)}

    names = wanted or sorted(entry.circuit for entry in parameters.baseline.circuits)
    plan: list[tuple[str, int]] = []
    for name in names:
        if not track_path(settings, name).is_file():
            continue
        distance = laps if (laps > 0 and len(names) == 1) else distances.get(name, 0)
        if distance >= _MIN_RACE_LAPS:
            plan.append((name, distance))
    return plan


@app.command()
def validate(
    free_runs: int = typer.Option(
        0, help="Seeds per race in free mode. Zero runs replay mode only, which is much faster."
    ),
    limit: int | None = typer.Option(None, help="Validate only the first N holdout races."),
    per_race: bool = typer.Option(False, help="Also print a row per race."),
) -> None:
    """Measure the simulator against the held-out races, and print the error.

    This is the command that decides whether the project may call itself a digital twin. It refuses
    to run if the parameter file was fitted on a season being validated, because then every number
    it printed would be meaningless.
    """
    settings = get_settings()
    typer.echo(
        f"Validating on holdout seasons {list(settings.data.holdout_seasons)}; "
        f"parameters fitted on {list(settings.data.train_seasons)}."
    )
    try:
        report = validate_holdout(settings, free_runs=free_runs, limit=limit)
    except ValueError as error:
        typer.echo(f"\n{error}")
        raise typer.Exit(code=1) from error

    typer.echo(f"{report.n_races} races.\n")
    header = (
        f"{'mode':<22}{'posMAE':>8}{'grid':>8}"
        f"{'spearman':>10}{'winner':>9}{'lapMAE':>9}{'gapMAE':>9}"
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for anchor in (AnchorMode.ANCHORED, AnchorMode.FITTED):
        for source in ("grid", "oracle"):
            summary = report.summary(anchor, pace_source=source)
            if not summary:
                continue
            typer.echo(
                f"{f'{anchor}/{source}':<22}"
                f"{summary['position_mae']:>8.2f}"
                f"{summary['grid_position_mae']:>8.2f}"
                f"{summary['order_spearman']:>10.3f}"
                f"{summary['winner_accuracy']:>8.0%}"
                f"{summary['lap_time_mae_s']:>9.2f}"
                f"{summary['finish_gap_mae_s']:>9.1f}"
            )
    typer.echo(
        "\nposMAE is the twin's mean finishing-position error. `grid` is the same error for a model"
        "\nthat predicts everybody finishes where they qualified -- the twin has to beat it to mean"
        "\nanything. A row marked `oracle` was handed each car's true race pace: it is a diagnostic"
        "\nand never a prediction, and its distance from `grid` is the cost of forecasting pace."
    )

    if per_race:
        frame = report.replay_frame().filter(
            (pl.col("anchor_mode") == str(AnchorMode.ANCHORED)) & (pl.col("pace_source") == "grid")
        )
        typer.echo(
            "\n"
            + _table(
                frame.select(
                    "event",
                    "n_compared",
                    "n_retired_excluded",
                    "position_mae",
                    "grid_position_mae",
                    "order_spearman",
                    "lap_time_mae_s",
                    "finish_gap_mae_s",
                ).sort("position_mae")
            )
        )

    if report.free:
        typer.echo("\n" + _table(report.free_frame()))


# --------------------------------------------------------------------------- P3/P4: agents

_HOLDOUT_CIRCUITS = 6
"""Circuits the PPO policy never trains at, chosen by the configured seed."""


def _strategy_setup() -> tuple[AppSettings, ParameterSet, dict[str, int], list[str], list[str]]:
    from apex.agents.experiment import race_distances, split_circuits

    settings = get_settings()
    path = params_path(settings)
    if not path.is_file():
        typer.echo("No parameters fitted yet. Run `apex calibrate`.")
        raise typer.Exit(code=1)
    parameters = ParameterSet.read(path)
    fitted = {entry.circuit for entry in parameters.baseline.circuits}
    distances = {
        circuit: laps
        for circuit, laps in race_distances(settings.paths.processed / "laps").items()
        if circuit in fitted
    }
    train_on, held_out = split_circuits(distances, holdout=_HOLDOUT_CIRCUITS, seed=settings.seed)
    return settings, parameters, distances, train_on, held_out


@app.command()
def plan(
    circuit: str = typer.Option(..., help="Circuit, as the parameter file names it."),
    laps: int = typer.Option(..., help="Race distance."),
) -> None:
    """Solve one circuit's strategy exactly, with and without safety cars, and print the plans."""
    from apex.agents.dp import solve
    from apex.agents.model import RaceModel

    settings = get_settings()
    parameters = ParameterSet.read(params_path(settings))
    scenario = from_grid(
        parameters,
        circuit=circuit,
        season=2025,
        total_laps=laps,
        grid=["EGO", "R01"],
        settings=settings,
    )
    for stochastic in (False, True):
        policy = solve(RaceModel.for_scenario(parameters, scenario, stochastic=stochastic))
        label = "with safety cars   " if stochastic else "without safety cars"
        best = policy.best_start()
        typer.echo(
            f"{label}  expected {policy.expected_time():8.1f}s  plan {policy.plan().describe():<22}"
            f"  best start {best} ({policy.expected_time(best):.1f}s)"
        )


@app.command()
def train(
    *,
    world: str = typer.Option("stochastic", help="deterministic or stochastic."),
    steps: int = typer.Option(1_500_000, help="Environment decisions to train for."),
    seed: int = typer.Option(0, help="Seed for the learner (the races are seeded separately)."),
    init: str = typer.Option("scratch", help="scratch, or dp to clone the DP policy first."),
    learning_rate: float = typer.Option(3e-4, help="PPO learning rate."),
    entropy: float = typer.Option(0.01, help="Entropy bonus."),
) -> None:
    """Train the PPO pit wall in the full simulator, at every circuit but the held-out ones."""
    from apex.rl.bc import clone, collect
    from apex.rl.env import DETERMINISTIC, STOCHASTIC, RaceEnv
    from apex.rl.ppo import Policy, PPOConfig, save
    from apex.rl.ppo import train as train_ppo

    settings, parameters, distances, train_on, held_out = _strategy_setup()
    chosen = {"deterministic": DETERMINISTIC, "stochastic": STOCHASTIC}[world]
    typer.echo(f"Training in the {world} world at {len(train_on)} circuits; held out: {held_out}")
    circuits = {c: distances[c] for c in train_on}
    config = PPOConfig(
        total_steps=steps, seed=seed, learning_rate=learning_rate, entropy_coef=entropy
    )
    name = f"ppo_{world}" if init == "scratch" else f"bc_ppo_{world}"
    out = PROJECT_ROOT / "models" / f"{name}.pt"

    def make(_: int) -> RaceEnv:
        return RaceEnv(parameters, circuits, world=chosen, settings=settings)

    start = None
    if init == "dp":
        env = make(0)
        typer.echo("Collecting DP demonstrations...")
        demos = collect(env, 3_000, seed=seed)
        n_obs = env.observation_space.shape[0]  # type: ignore[index]
        start = Policy(n_obs, env.n_actions, config.hidden)
        agreement = clone(start, demos, log=typer.echo)
        typer.echo(
            f"Cloned DP from {len(demos.action):,} decisions; stop agreement {agreement:.3f}"
        )
        save(start, config, PROJECT_ROOT / "models" / f"bc_{world}.pt")
    policy, history = train_ppo(make, config, log=typer.echo, checkpoint=out, init=start)
    save(policy, config, out)
    pl.DataFrame(history).write_csv(PROJECT_ROOT / "models" / f"{name}_history.csv")
    typer.echo(f"Saved {out.relative_to(PROJECT_ROOT)}")


@app.command()
def compete(
    episodes: int = typer.Option(20, help="Races per circuit per strategy."),
    mcts_episodes: int = typer.Option(4, help="Races per circuit for MCTS, which plans every lap."),
) -> None:
    """Race every strategy through the same seeded races, in both worlds, and report the result."""
    from apex.agents.experiment import run_experiment, standard_agents
    from apex.agents.report import write_report
    from apex.rl.env import DETERMINISTIC, STOCHASTIC
    from apex.rl.ppo import load

    settings, parameters, distances, _, held_out = _strategy_setup()
    policies: dict[str, object] = {}
    for world in ("deterministic", "stochastic"):
        for stem, label in (("ppo", "PPO"), ("bc", "BC of DP"), ("bc_ppo", "BC + PPO")):
            path = PROJECT_ROOT / "models" / f"{stem}_{world}.pt"
            if path.is_file():
                policies[f"{label}, trained {world}"] = load(path)
    agents = standard_agents(policies)
    mcts = next(name for name in agents if name.startswith("MCTS"))
    outcomes = run_experiment(
        parameters,
        settings,
        distances,
        agents,
        (DETERMINISTIC, STOCHASTIC),
        episodes=episodes,
        episodes_for={mcts: mcts_episodes},
        log=typer.echo,
    )
    frame = pl.DataFrame([o.__dict__ for o in outcomes])
    results = PROJECT_ROOT / "docs" / "results"
    results.mkdir(parents=True, exist_ok=True)
    # Parquet, not CSV: as CSV the race-by-race table is over the 512 KB file-size hook.
    frame.write_parquet(results / "compete.parquet")
    report = write_report(
        outcomes,
        parameters=parameters,
        settings=settings,
        distances=distances,
        held_out=held_out,
        path=PROJECT_ROOT / "docs" / "strategy_report.md",
    )
    typer.echo("\n" + report)


if __name__ == "__main__":  # pragma: no cover
    app()
