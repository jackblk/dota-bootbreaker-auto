# Bootbreaker Autoplayer

A Python bot that auto-plays the Dota 2 **Bootbreaker** arcade minigame — it
launches, aims, and tracks the boot to keep the ball alive as long as possible.

**Windows only.**

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync
```

## Run

```sh
uv run python -m bootbreaker            # play
uv run python -m bootbreaker --debug    # play with live overlay window
```

Open Dota 2 and press **F8** to start/pause the bot (it starts paused).
The play region is auto-detected each run (no config file), so it works across
resolutions and DPI/UI-scale changes with no setup.

## Test

```sh
uv run pytest
```
