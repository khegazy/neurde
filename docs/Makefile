.PHONY: help extensions shaders api api-watch html incremental build preview check clean

# `uv run` syncs the environment first, and a sync that fails (h5py has no wheel on some
# interpreters) deletes a working .venv. Run in the environment as it is; `uv sync` sets it up.
UV_RUN ?= uv run --no-sync

help:
	@echo "Neurde Documentation Build System"
	@echo "--------------------------------"
	@echo "make extensions - Install the Quarto extensions (typst-render, interlinks)"
	@echo "make shaders    - Compile the Slang shaders of the hero demo to WGSL"
	@echo "make api        - Write the API plan from neurde/public.py, extract docstrings, fetch inventories"
	@echo "make api-watch  - Rebuild the API reference when the package changes"
	@echo "make html       - Render the final static website"
	@echo "make incremental - Render only the pages that changed since the last build"
	@echo "make build      - Run the complete pipeline (api -> html)"
	@echo "make preview    - Start a live-reloading local server"
	@echo "make check      - Check the links and anchors of the docs sources"
	@echo "make clean      - Delete all generated artifacts and build folders"

# The extensions are not tracked (docs/_extensions is ignored): install them once. `quarto add`
# reads the whole project, and reference/index.qmd includes _api_index.qmd, which `make api`
# writes and git does not track, so the API reference comes first.
extensions: api
	quarto add --no-prompt mcanouil/quarto-typst-render@0.19.0
	quarto add --no-prompt machow/quartodoc

# The hero demo's shaders are Slang sources (assets/shaders/*.slang) that the browser loads
# as WGSL. The compiled files are not tracked. `python ../scripts/install_slang.py` installs
# slangc into ../.tools/slang when it is not on the PATH. A module named common*.slang is a library
# that the others import, so it is not compiled alone and a change to it rebuilds every shader.
SLANGC ?= $(shell test -x ../.tools/slang/bin/slangc && echo ../.tools/slang/bin/slangc || echo slangc)
SHADERS := $(patsubst %.slang,%.wgsl,$(filter-out assets/shaders/common%.slang,$(wildcard assets/shaders/*.slang)))

shaders: $(SHADERS)

assets/shaders/%.wgsl: assets/shaders/%.slang $(wildcard assets/shaders/common*.slang)
	$(SLANGC) $< -target wgsl -o $@

api:
	@echo "Generating Quartodoc API Reference..."
	$(UV_RUN) python ../scripts/docs_api.py
	$(UV_RUN) quartodoc build --config _quartodoc.yml
	$(UV_RUN) quartodoc interlinks

api-watch:
	$(UV_RUN) quartodoc build --config _quartodoc.yml --watch

html:
	@echo "Rendering Quarto Site..."
	quarto render

# Renders the pages whose source, includes or (for pages with code) library changed, and
# merges them into _site. The whole site when a file that every page reads changed.
incremental:
	$(UV_RUN) python ../scripts/docs_incremental.py

build: shaders api html
	@echo "Build complete! Output is in _site/"

preview: shaders api
	@echo "Starting live preview server..."
	quarto preview

check:
	$(UV_RUN) python ../scripts/docs_linkcheck.py

clean:
	@echo "Cleaning up generated files..."
	rm -rf _site _inv
	rm -f assets/shaders/*.wgsl
	find reference -maxdepth 1 ! -name 'index.qmd' -type f -exec rm {} +
