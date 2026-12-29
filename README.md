mypy src examoles tests
ruff check .
pytest -v
python examples/demo_2d_surface.py
python examples/demo_mlp_3d.py