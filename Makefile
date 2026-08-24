.PHONY: test coverage clean help build-wheels build-wheel dist upload-test upload release

# Configuration
PYTHON_VERSIONS := 3.9 3.10 3.11 3.12 3.13 3.14
DIST_DIR := dist
BUILD_DIR := build
WHEEL_DIR := wheelhouse

# Default target
help:
	@echo "Available commands:"
	@echo "  Development:"
	@echo "    test          - Run tests with coverage reporting"
	@echo "    coverage      - Update coverage badge in README"
	@echo "    test-only     - Run tests without coverage"
	@echo "    install-dev   - Install development dependencies"
	@echo "    clean         - Clean coverage and cache files"
	@echo ""
	@echo "  Building:"
	@echo "    build-wheel   - Build wheel for current Python version"
	@echo "    build-wheels  - Build cross-platform wheels using cibuildwheel (requires Docker for Linux)"
	@echo "    build-macos   - Build macOS wheels only using cibuildwheel"
	@echo "    build-linux   - Build manylinux wheels only using cibuildwheel"
	@echo "    build-local   - Build wheels locally for available Python versions"
	@echo "    dist          - Create source distribution"
	@echo ""
	@echo "  Release:"
	@echo "    upload-test   - Upload to TestPyPI"
	@echo "    upload        - Upload to PyPI"
	@echo "    release       - Full release (clean, build, test, upload)"


install:
	rm -rf _skbuild/ molbar.egg-info/ CMakeCache.txt CMakeFiles/ _cmake_test_compile/ && pip install .
build: 
	rm -rf _skbuild/ molbar.egg-info/ CMakeCache.txt CMakeFiles/ _cmake_test_compile/ && python setup.py build_ext --inplace
install-e:
	rm -rf _skbuild/ molbar.egg-info/ CMakeCache.txt CMakeFiles/ _cmake_test_compile/ && python setup.py build_ext --inplace && pip install -e .
# Run tests with coverage
test:
	pytest 

# Update coverage badge
coverage:
	python -m pytest --cov=molbar --cov-report=xml
	python scripts/update_coverage_badge.py

# Run tests without coverage
test-only:
	python -m pytest --no-cov

# Clean coverage and cache files
clean:
	rm -rf htmlcov/
	rm -f coverage.xml
	rm -f .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# Install development dependencies
install-requirements:
	pip install -r requirements-dev.txt

# ============================================================================
# Building and Distribution
# ============================================================================

# Clean all build artifacts
clean-build:
	rm -rf $(BUILD_DIR)/
	rm -rf _skbuild/
	rm -rf molbar.egg-info/
	rm -rf *.egg-info/
	rm -rf CMakeCache.txt CMakeFiles/ _cmake_test_compile/

# Build wheel for current Python version
build-wheel: clean-build
	python -m pip install --upgrade build
	python -m build --wheel --outdir $(WHEEL_DIR)

# Build source distribution
dist: clean-build
	python -m pip install --upgrade build
	python -m build --sdist --outdir $(DIST_DIR)

# Build wheels using cibuildwheel (cross-platform)
build-wheels: clean-build
	@echo "Building cross-platform wheels with cibuildwheel..."
	@echo "This will build macOS wheels natively and manylinux wheels via Docker"
	python -m pip install --upgrade cibuildwheel
	python -m cibuildwheel --output-dir $(WHEEL_DIR)

# Build macOS wheels only
build-macos: clean-build
	@echo "Building macOS wheels only..."
	python -m pip install --upgrade cibuildwheel
	CIBW_PLATFORM=macos python -m cibuildwheel --output-dir $(WHEEL_DIR)

# Build manylinux wheels via Docker (Linux only)
build-linux:
	@echo "Cleaning build directories..."
	rm -rf build/
	rm -rf dist/
	rm -rf wheelhouse/
	rm -rf _skbuild/
	rm -rf molbar.egg-info/
	rm -rf *.egg-info/
	@echo "Building manylinux wheels via Docker..."
	python -m pip install --upgrade cibuildwheel
	CIBW_PLATFORM=linux python -m cibuildwheel --output-dir wheelhouse

# Build manylinux wheels for x86_64 only (most common architecture)
build-linux-x86:
	@echo "Building manylinux x86_64 wheels via Docker..."
	python -m pip install --upgrade cibuildwheel
	CIBW_PLATFORM=linux CIBW_ARCHS=x86_64 python -m cibuildwheel --output-dir wheelhouse

# Repair macOS wheels to set proper deployment target
repair-wheels:
	@echo "Repairing macOS wheels - fixing platform tags to macOS 11..."
	@python -m pip install --upgrade delocate wheel
	@mkdir -p $(WHEEL_DIR)/fixed
	@for wheel in $(WHEEL_DIR)/*.whl; do \
		if [ -f "$$wheel" ] && [[ "$$wheel" == *"macosx"* ]]; then \
			filename=$$(basename "$$wheel"); \
			echo "Fixing $$filename"; \
			new_name=$$(echo "$$filename" | sed 's/macosx_[0-9]*_0/macosx_11_0/g'); \
			cp "$$wheel" "$(WHEEL_DIR)/fixed/$$new_name"; \
			delocate-wheel -w $(WHEEL_DIR)/fixed -v "$(WHEEL_DIR)/fixed/$$new_name"; \
		fi; \
	done
	@if [ -d "$(WHEEL_DIR)/fixed" ]; then \
		mv $(WHEEL_DIR)/*.whl $(WHEEL_DIR)/old/ 2>/dev/null || mkdir -p $(WHEEL_DIR)/old && mv $(WHEEL_DIR)/*.whl $(WHEEL_DIR)/old/; \
		mv $(WHEEL_DIR)/fixed/*.whl $(WHEEL_DIR)/; \
		rm -rf $(WHEEL_DIR)/fixed $(WHEEL_DIR)/old; \
		echo "✅ Wheels repaired and retagged for macOS 11"; \
	fi
	@ls -la $(WHEEL_DIR)/*.whl

# Build wheels locally for available Python versions (fallback)
build-local: clean-build
	@echo "Building wheels locally for available Python versions..."
	@mkdir -p $(WHEEL_DIR)
	@python3 -m pip install --quiet delocate 2>/dev/null || pip install --quiet delocate
	@success_count=0; \
	for version in $(PYTHON_VERSIONS); do \
		python_cmd="python$$version"; \
		if command -v $$python_cmd >/dev/null 2>&1; then \
			echo ""; \
			echo "===> Building wheel for Python $$version"; \
			if ! $$python_cmd -c "import build, pytest" 2>/dev/null; then \
				echo "  Installing build dependencies..."; \
				if ! $$python_cmd -m pip install --quiet --upgrade build pytest 2>/dev/null; then \
					echo "  Creating temporary venv for Python $$version..."; \
					rm -rf .build_venv_$$version; \
					$$python_cmd -m venv .build_venv_$$version && \
					.build_venv_$$version/bin/pip install --quiet --upgrade build pip setuptools wheel scikit-build cmake ninja numpy pytest pytest-cov scipy tqdm joblib ase pyyaml && \
					python_cmd="$$(pwd)/.build_venv_$$version/bin/python"; \
				fi; \
			fi; \
			python_abs=$$(command -v $$python_cmd || echo $$python_cmd); \
			if [[ "$$python_abs" != /* ]]; then \
				python_abs="$$(pwd)/$$python_abs"; \
			fi; \
			echo "  Building wheel with MACOSX_DEPLOYMENT_TARGET=11.0..."; \
			if env MACOSX_DEPLOYMENT_TARGET=11.0 $$python_abs -m build --wheel --outdir $(WHEEL_DIR); then \
				wheel_file=$$(ls -t $(WHEEL_DIR)/*.whl | head -1); \
				original_name=$$(basename "$$wheel_file"); \
				echo "✅ Successfully built wheel: $$original_name"; \
				echo "  Repairing wheel with delocate..."; \
				temp_dir=$$(mktemp -d); \
				if delocate-wheel -w "$$temp_dir" -v "$$wheel_file" >/dev/null 2>&1; then \
					repaired_wheel=$$(ls "$$temp_dir"/*.whl 2>/dev/null | head -1); \
					if [ -f "$$repaired_wheel" ]; then \
						rm -f "$$wheel_file"; \
						target_name=$$(echo "$$original_name" | sed 's/macosx_[0-9]*_0/macosx_11_0/g'); \
						mv -f "$$repaired_wheel" "$(WHEEL_DIR)/$$target_name"; \
						wheel_file="$(WHEEL_DIR)/$$target_name"; \
						echo "  ✓ Wheel repaired and libraries bundled: $$target_name"; \
					else \
						echo "  ⚠ Delocate did not produce output, wheel may not be portable"; \
					fi; \
				else \
					echo "  ⚠ Delocate failed, wheel may not be portable"; \
				fi; \
				rm -rf "$$temp_dir"; \
				echo "  Testing wheel installation and import..."; \
				if $$python_abs -m pip install --force-reinstall --quiet "$$wheel_file" && \
				   $$python_abs -c "import molbar" 2>/dev/null; then \
					echo "  ✓ Wheel installation and import successful"; \
					echo "  Running pytest from temp directory to avoid importing source..."; \
					test_dir=$$(mktemp -d); \
					cp -r tests "$$test_dir/"; \
					if (cd "$$test_dir" && $$python_abs -m pytest tests/ -x --tb=short -q); then \
						echo "  ✓ All tests passed for Python $$version"; \
						success_count=$$((success_count + 1)); \
					else \
						echo "  ✗ Tests failed for Python $$version"; \
					fi; \
					rm -rf "$$test_dir"; \
				else \
					echo "  ✗ Wheel installation or import failed for Python $$version"; \
				fi; \
			else \
				echo "❌ Failed to build wheel for Python $$version"; \
			fi; \
			rm -rf .build_venv_$$version; \
		else \
			echo "⚠️  Python $$version not found, skipping"; \
		fi; \
	done; \
	echo ""; \
	echo "=========================================="; \
	echo "Build summary: $$success_count wheels built and tested successfully"; \
	echo "=========================================="; \
	ls -la $(WHEEL_DIR)/*.whl 2>/dev/null || echo "No wheels found in $(WHEEL_DIR)"

# Test wheels before upload
test-wheels:
	@echo "Testing built wheels..."
	@if [ ! -d "$(WHEEL_DIR)" ] && [ ! -d "$(DIST_DIR)" ]; then \
		echo "No wheels found. Run 'make build-wheels' first."; \
		exit 1; \
	fi
	@for wheel in $(WHEEL_DIR)/*.whl $(DIST_DIR)/*.whl; do \
		if [ -f "$$wheel" ]; then \
			echo "Testing $$wheel"; \
			python -m pip install "$$wheel[test]" --force-reinstall; \
			python -m pytest tests/ -x; \
		fi; \
	done

# Upload to TestPyPI
upload-test: 
	python -m pip install --upgrade twine
	python -m twine upload --repository testpypi $(WHEEL_DIR)/* $(DIST_DIR)/* || \
	python -m twine upload --repository testpypi dist/*

# Upload to PyPI
upload:
	python -m pip install --upgrade twine
	python -m twine upload $(WHEEL_DIR)/* $(DIST_DIR)/* || \
	python -m twine upload dist/*

# Full release workflow
release: clean-build build-wheels dist test-wheels
	@echo "Release built and tested successfully!"
	@echo "To upload to TestPyPI: make upload-test"
	@echo "To upload to PyPI: make upload"
