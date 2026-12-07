"""NPZ member names, headers, manifest validation, and projection."""

import json

import pytest

np = pytest.importorskip("numpy")

from retriever.storage import Storage


def test_npz_preserves_double_underscore_columns(tmp_path):
    path = tmp_path / "columns.npz"
    col = np.ma.array([3, 7], mask=[False, True])
    Storage.from_numpy([0, 1], {"__quality": col}).save(path)
    assert Storage.open(path).column("__quality").tolist() == [3, None]
    np.savez(path, time_s=[0, 1], __quality=[3, 7])
    assert Storage.open(path).column("__quality").tolist() == [3, 7]


@pytest.mark.parametrize("name", ["__retriever__", "__mask__/x", "file", "allow_pickle"])
def test_reserved_npz_name_fails_before_writing(tmp_path, name):
    path = tmp_path / "original.npz"
    path.write_bytes(b"original")
    cols = {"x": np.ma.array([3], mask=[True]), name: [4]}
    with pytest.raises(ValueError, match="reserved"):
        Storage.from_numpy([0], cols).save(path)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("reserved", ["__retriever__", "__mask__/x"])
def test_npz_rejects_reserved_declared_column_even_on_projection(tmp_path, reserved):
    path = tmp_path / "columns.npz"
    info = json.dumps({"time": "time_s", "columns": ["time_s", "x", reserved]})
    np.savez(path, time_s=[0], x=[4], __retriever__=info)
    with pytest.raises(ValueError, match="reserved"):
        Storage.open(path, columns=["x"])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("columns", [None, ["x"], ["x.npy"]])
def test_npz_uses_exact_members_for_data_and_masks(tmp_path, reverse, columns):
    path = tmp_path / "names.npz"
    pairs = [("x", np.ma.array([3, 4], mask=[False, True])),
             ("x.npy", np.ma.array([7, 8], mask=[True, False]))]
    Storage.from_numpy([0, 1], dict(reversed(pairs) if reverse else pairs)).save(path)
    loaded = Storage.open(path, columns=columns)
    expected = {"x": [3, None], "x.npy": [None, 8]}
    chosen = list(expected) if columns is None else columns
    assert set(loaded.names) == {"time_s", *chosen}
    for name in chosen:
        assert loaded[name].tolist() == expected[name]


@pytest.mark.parametrize("columns", [None, ["x"]])
def test_npz_explicit_time_overrides_stored_axis(tmp_path, columns):
    path = tmp_path / "clock.npz"
    Storage.from_numpy([0, 1], {"t": [10, 20], "x": [7, 8]}).save(path)
    selected = Storage.open(path, time="t", columns=columns)
    assert selected.time_name == "t"
    assert list(selected.times) == [10, 20]
    assert set(selected.names) == ({"t", "x", "time_s"} if columns is None else {"t", "x"})


def test_npz_missing_requested_column_raises(tmp_path):
    path = tmp_path / "clock.npz"
    np.savez(path, t=[10, 20], x=[7, 8])
    with pytest.raises(KeyError, match="absent"):
        Storage.open(path, time="t", columns=iter(["x", "absent"]))
    assert list(Storage.open(path, time="t", columns=[]).times) == [10, 20]


@pytest.mark.parametrize("columns", [None, ["a"], []])
def test_plain_npz_without_a_time_column(tmp_path, columns):
    path = tmp_path / "plain.npz"
    np.savez(path, a=[1, 2], b=[3, 4])
    store = Storage.open(path, columns=columns)
    assert store.time_name is None and store.num_rows == 2
    assert list(store.names) == (["a", "b"] if columns is None else columns)
    if "a" in store.names:
        assert store.column("a").tolist() == [1, 2]
    with pytest.raises(KeyError, match="absent"):
        Storage.open(path, time="absent", columns=columns)


def test_npz_empty_projection_save_keeps_rows(tmp_path):
    path = tmp_path / "plain.npz"
    saved = tmp_path / "empty.npz"
    np.savez(path, a=[1, 2])
    Storage.open(path, columns=[]).save(saved)
    with np.load(saved) as archive:
        assert json.loads(str(archive["__retriever__"]))["num_rows"] == 2
    for projection in (None, []):
        reopened = Storage.open(saved, columns=projection)
        assert (reopened.num_rows, tuple(reopened.names), reopened.time_name) == (2, (), None)


@pytest.mark.parametrize("columns", [None, ["a"], ["b"], []])
def test_npz_rejects_inconsistent_rows_before_projection(tmp_path, columns):
    path = tmp_path / "rows.npz"
    np.savez(path, a=[1, 2], b=[3, 4, 5])
    with pytest.raises(ValueError, match="rows"):
        Storage.open(path, columns=columns)
    np.savez(path, a=[1, 2], b=[3, 4], __retriever__=json.dumps({"num_rows": 3}))
    with pytest.raises(ValueError, match="rows"):
        Storage.open(path, columns=columns)


@pytest.mark.parametrize("columns", [None, ["a"], []])
def test_npz_checks_scalar_and_mask_shape_before_projection(tmp_path, columns):
    path = tmp_path / "shape.npz"
    np.savez(path, a=[1, 2], b=np.array(3))
    with pytest.raises(ValueError, match="row"):
        Storage.open(path, columns=columns)
    np.savez(path, a=[1, 2], b=[[1], [2]], **{"__mask__/b": [True, False]})
    with pytest.raises(ValueError, match="mask.*shape"):
        Storage.open(path, columns=columns)


@pytest.mark.parametrize("columns", [[], ["a"]])
def test_projection_reads_only_header_of_unused_npz_member(tmp_path, monkeypatch, columns):
    import zipfile

    path = tmp_path / "compressed.npz"
    np.savez_compressed(path, unused=np.zeros((2, 8192)), a=[1, 2])
    read_sizes = []
    read = zipfile.ZipExtFile.read

    def track(stream, size=-1):
        data = read(stream, size)
        if stream.name == "unused.npy":
            read_sizes.append(len(data))
        return data

    monkeypatch.setattr(zipfile.ZipExtFile, "read", track)
    assert Storage.open(path, columns=columns).num_rows == 2
    assert 0 < sum(read_sizes) < 512


@pytest.mark.parametrize("shape", [(-1,), (2, -1), (-1, -1)])
@pytest.mark.parametrize("columns", [None, [], ["invalid"]])
def test_npz_rejects_negative_dimensions_before_projection(tmp_path, columns, shape):
    import io
    import zipfile

    path = tmp_path / "invalid.npz"

    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {
        "descr": "<i4", "fortran_order": False, "shape": shape,
    })
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("invalid.npy", header.getvalue())
    with pytest.raises(ValueError, match="negative dimension"):
        Storage.open(path, columns=columns)


@pytest.mark.parametrize("columns", [None, []])
@pytest.mark.parametrize("count", [1_000_000, 2])
def test_npz_member_size_must_match_header(tmp_path, columns, count):
    import io
    import zipfile

    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {
        "shape": (count,), "descr": "<f8", "fortran_order": False,
    })
    path = tmp_path / "size.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("x.npy", header.getvalue() + bytes(24))
    with pytest.raises(ValueError, match="size.*'x'"):
        Storage.open(path, columns=columns)


def test_npz_manifest_row_count_fits_python_length(tmp_path):
    import sys

    path = tmp_path / "empty.npz"
    for rows in (sys.maxsize, sys.maxsize + 1, 2**70):
        np.savez(path, __retriever__=json.dumps({"columns": [], "num_rows": rows}))
        if rows == sys.maxsize:
            assert len(Storage.open(path)) == rows
        else:
            with pytest.raises(ValueError, match="num_rows"):
                Storage.open(path)


def test_npz_missing_manifest_member_names_column(tmp_path):
    path = tmp_path / "missing.npz"
    np.savez(path, a=[1], __retriever__=json.dumps({"columns": ["a", "ghost"]}))
    with pytest.raises(KeyError, match="missing.*member.*ghost"):
        Storage.open(path, columns=["a"])
