# Whitepaper figure sources

The scripts here generate SVGs from the simulator, experiment tables, and
diagram code. Install the dependencies in the [main README](../README.md),
including Pillow from the training requirements.

From the repository root:

```sh
python3 figure_sources/build.py
```

The builder uses SDL’s dummy driver and parses each SVG. Output goes to
`figure_sources/output/`. Set `APEX_FIGURE_OUTPUT` to use another directory.
The published graphics are in `site/graphics/`. Figures with no source script
in the original project are available there as SVGs.
