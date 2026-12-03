from importlib.resources import files


def test_static_assets_are_available():
    """Visualization static files are bundled with the package."""
    static_dir = files("pythermondt.visualization").joinpath("static")
    assert static_dir.joinpath("index.html").is_file()
    assert static_dir.joinpath("app.js").is_file()
    assert static_dir.joinpath("api.js").is_file()
    assert static_dir.joinpath("styles.css").is_file()
    assert static_dir.joinpath("vendor", "plotly-cartesian-3.4.0.min.js").is_file()
    license_text = static_dir.joinpath("vendor", "plotly-LICENSE.txt").read_text(encoding="utf-8")
    assert "Permission is hereby granted" in license_text
    notices = static_dir.joinpath("vendor", "plotly-THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert "ieee754 1.2.1 (BSD-3-Clause)" in notices
