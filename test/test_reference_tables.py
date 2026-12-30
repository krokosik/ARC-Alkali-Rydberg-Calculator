# ruff: noqa: E741
"""
Tests of the tables that ARC keeps in its shared database.

Every test runs in new processes, with HOME set to a temporary folder, so that
it never touches the real ~/.arc-data. ARC finds its data folder when it is
imported, so this file must not import arc at the top.
"""

import multiprocessing
import os
import sqlite3
import traceback

import pytest

# 5S1/2 -> 5P3/2 of Rb87, from the literature file
LITERATURE_DME = 5.978
TRANSITION = (5, 0, 0.5, 5, 1, 1.5)

# Sr88 with preferQuantumDefects=False, as ARC 4b4573e calculated them,
# for the states (n, l, j, s)
SR_ENERGIES = {
    (5, 0, 0, 0): -5.694867028492927,
    (5, 1, 1, 0): -3.0046007341738696,
    (6, 0, 1, 1): -2.094518034604268,
    (5, 1, 2, 1): -3.847682868846963,
    (4, 2, 2, 0): -0.0011527644717437373,
    (10, 0, 0, 0): -0.3000460296874161,
    (20, 1, 1, 0): -0.045527026884156996,
    (60, 0, 0, 0): -0.00422812595603439,
}
SR_HIGHEST_MEASURED_N = 84


@pytest.fixture(autouse=True)
def temporaryHome(tmp_path, monkeypatch):
    for variable in ("HOME", "USERPROFILE", "XDG_DATA_HOME"):
        monkeypatch.setenv(variable, str(tmp_path))


def _child(queue, function, args):
    try:
        function(*args)
        queue.put(None)
    except BaseException:  # ARC calls exit() on database errors
        queue.put(traceback.format_exc())
        for argument in args:  # do not leave the other processes waiting
            if hasattr(argument, "abort"):
                argument.abort()


def _runInProcesses(*calls):
    """Runs (function, *args) calls in parallel and reports their errors."""
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_child, args=(queue, call[0], call[1:]))
        for call in calls
    ]
    for process in processes:
        process.start()
    try:
        errors = [queue.get(timeout=120) for _ in processes]
    finally:
        for process in processes:
            process.join(timeout=10)
            process.kill()
    errors = [error for error in errors if error is not None]
    assert not errors, "\n".join(errors)


def _literatureDME(atom):
    return atom.getReducedMatrixElementJ(*TRANSITION)


def _barrier(parties):
    return multiprocessing.get_context("spawn").Barrier(parties)


def _checkClose(value, expected):
    assert value == pytest.approx(expected, rel=1e-4)


def _copyWithRow(atom, fileName, copy, row):
    with open(os.path.join(atom.dataFolder, fileName)) as f:
        content = f.read().rstrip("\n")
    with open(os.path.join(atom.dataFolder, copy), "w") as f:
        f.write(content + "\n" + row)


def _appendRow(atom, fileName, row):
    _copyWithRow(atom, fileName, fileName, row)


def _checkUnchangedStartChangesNothing():
    import arc

    def version(atom):
        # SQLite changes this number for every DROP or CREATE
        return atom.conn.execute("PRAGMA schema_version").fetchone()[0]

    for name in ("Rubidium87", "Strontium88"):
        before = version(getattr(arc, name)())
        assert version(getattr(arc, name)()) == before


def _checkMissingFileGivesEmptyTable():
    from arc import Rubidium87

    class Missing(Rubidium87):
        literatureDMEfilename = "missing.csv"

    assert not Missing().getLiteratureDME(*TRANSITION)[0]
    assert Rubidium87().getLiteratureDME(*TRANSITION)[0]


def _checkCalculatedValuesAreKept():
    from arc import Rubidium87

    atom = Rubidium87()
    count = "SELECT COUNT(*) FROM dipoleME"
    assert atom.conn.execute(count).fetchone()[0] > 1000  # come with ARC
    atom.conn.execute("DELETE FROM dipoleME")
    atom.conn.execute("INSERT INTO dipoleME VALUES (1,0,1,2,1,1,123)")
    atom.conn.commit()
    assert Rubidium87().conn.execute(count).fetchone()[0] == 1


def _checkChangedCSVIsRebuilt():
    from arc import Rubidium87

    atom = Rubidium87()
    assert _literatureDME(atom) == pytest.approx(LITERATURE_DME, abs=1e-3)

    _appendRow(
        atom,
        atom.literatureDMEfilename,
        '5;0;0.5;5;1;1.5;6.0;"test";1;0.0;"test";"test"',
    )
    _appendRow(
        atom,
        atom.hyperfineStructureData,
        '99,0,0.5,1.0,2.0,0,0,0,comment,"test","test"',
    )
    changed = Rubidium87()

    assert _literatureDME(changed) == pytest.approx(6.0)
    assert changed.getHFSCoefficients(99, 0, 0.5) == (1.0, 2.0)
    # a connection opened before the rebuild sees the new table
    assert _literatureDME(atom) == pytest.approx(6.0)


def _checkChangedTableIsRestored():
    from arc import Rubidium87

    atom = Rubidium87()
    query = "SELECT * FROM literatureDME"
    rows = atom.conn.execute(query).fetchall()
    # a table that is empty, as an older version of ARC leaves it for a moment
    # at every start, or that has other values or additional rows
    for change in (
        "DELETE FROM literatureDME",
        "UPDATE literatureDME SET dme=123",
        "INSERT INTO literatureDME SELECT * FROM literatureDME",
    ):
        atom.conn.execute(change)
        atom.conn.commit()
        assert Rubidium87().conn.execute(query).fetchall() == rows


def _checkFailedRebuildKeepsOldTable():
    from arc import Rubidium87

    class FailingInsert(Rubidium87):
        def _databaseInit(self):
            super()._databaseInit()
            self.conn.set_authorizer(
                lambda action, table, *_: (
                    sqlite3.SQLITE_DENY
                    if action == sqlite3.SQLITE_INSERT
                    and table == "literatureDME"
                    else sqlite3.SQLITE_OK
                )
            )

    atom = Rubidium87()
    query = "SELECT * FROM literatureDME"
    rows = atom.conn.execute(query).fetchall()
    _appendRow(
        atom,
        atom.literatureDMEfilename,
        '5;0;0.5;5;1;1.5;6.0;"test";1;0.0;"test";"test"',
    )

    with pytest.raises(sqlite3.DatabaseError):
        FailingInsert()

    assert atom.conn.execute(query).fetchall() == rows


def _checkSkippedStartKeepsEnergyLevels():
    from arc import Strontium88

    def check(atom):
        assert atom.NISTdataLevels == SR_HIGHEST_MEASURED_N
        for (n, l, j, s), energy in SR_ENERGIES.items():
            assert atom.getEnergy(n, l, j, s=s) == pytest.approx(
                energy, rel=1e-12
            )

    check(Strontium88(preferQuantumDefects=False))
    check(Strontium88(preferQuantumDefects=False))


def _checkChangedEnergyLevelsAreStored():
    from arc import Strontium88

    class OtherThreshold(Strontium88):
        ionisationEnergy = Strontium88.ionisationEnergy + 1

    def energy(atomClass, n=20):
        atom = atomClass(preferQuantumDefects=False)
        return atom.getEnergy(n, 1, 1, s=0)

    expected = SR_ENERGIES[20, 1, 1, 0]
    assert energy(Strontium88) == pytest.approx(expected)
    assert energy(OtherThreshold) == pytest.approx(expected - 1)
    assert energy(Strontium88) == pytest.approx(expected)

    atom = Strontium88()
    _appendRow(atom, atom.levelDataFromNIST, "200,1,0,1,45000.0,[x],1")
    changed = Strontium88(preferQuantumDefects=False)
    assert changed.NISTdataLevels == 200
    assert changed._getSavedEnergy(200, 1, 1, s=0) != 0


def _checkReadersDuringRebuild():
    """Reads with a second connection before every statement of a rebuild."""
    from arc import Rubidium87, Strontium88

    def rebuild(atomClass, check, **changes):
        reader = atomClass(preferQuantumDefects=False)
        checks = []

        def onStatement(statement):
            # sqlite3 ignores errors in this callback, so collect them
            try:
                check(reader)
                if statement.startswith("DROP"):
                    with pytest.raises(sqlite3.OperationalError):
                        other.execute("BEGIN IMMEDIATE")
                checks.append(None)
            except BaseException:
                checks.append(traceback.format_exc())

        class Changed(atomClass):
            def _databaseInit(self):
                super()._databaseInit()
                self.conn.set_trace_callback(onStatement)

        database = os.path.join(reader.dataFolder, reader.precalculatedDB)
        other = sqlite3.connect(database, timeout=0)
        for name, value in changes.items():
            setattr(Changed, name, value)
        Changed(preferQuantumDefects=False)
        assert len(checks) > 5
        assert not any(checks), "\n".join(filter(None, checks))

    atom = Rubidium87()
    # store the calculated value too, so that a reader that does not find the
    # literature value gets this one without an error
    atom.getRadialMatrixElement(*TRANSITION, useLiterature=False)
    row = '20;0;0.5;21;1;1.5;6.0;"test";1;0.0;"test";"test"'
    _copyWithRow(atom, atom.literatureDMEfilename, "variant.csv", row)
    rebuild(
        Rubidium87,
        lambda reader: _checkClose(_literatureDME(reader), LITERATURE_DME),
        literatureDMEfilename="variant.csv",
    )

    row = "200,1,0,1,45000.0,[x],1"
    _copyWithRow(atom, Strontium88.levelDataFromNIST, "levels.csv", row)
    state = (20, 1, 1, 0)
    rebuild(
        Strontium88,
        # without the measured level, ARC uses the quantum defect formula
        lambda reader: _checkClose(
            reader.getEnergy(*state), SR_ENERGIES[state]
        ),
        levelDataFromNIST="levels.csv",
    )


def _checkMatrixElementTablesAreCreatedLocked():
    """Nobody else can write between the check for a table and its creation."""
    from arc import Rubidium87, Strontium88

    for atomClass in (Rubidium87, Strontium88):
        database = os.path.join(atomClass.dataFolder, atomClass.precalculatedDB)
        other = sqlite3.connect(database, timeout=0)
        locked = []

        def onStatement(statement, other=other, locked=locked):
            if "sqlite_master" in statement and "ME" in statement:
                try:
                    other.execute("BEGIN IMMEDIATE")
                    other.rollback()
                    locked.append(False)
                except sqlite3.OperationalError:
                    locked.append(True)

        class Traced(atomClass):
            def _databaseInit(self, onStatement=onStatement):
                super()._databaseInit()
                self.conn.set_trace_callback(onStatement)

        Traced()
        assert locked == [True, True]


def _checkSameElementStoredByAnotherProcess():
    """A second connection stores the element during the calculation."""
    import arc

    alkali = (20, 0, 0.5, 21, 1, 1.5), (20, 0, 0.5, 21, 2, 2.5)
    divalent = (20, 0, 1, 21, 1, 2, 1), (20, 0, 1, 21, 2, 2, 1)
    for name, table, method, calculate, states in (
        (
            "Rubidium87",
            "dipoleME",
            "getRadialMatrixElement",
            "radialWavefunction",
            alkali[0],
        ),
        (
            "Rubidium87",
            "quadrupoleME",
            "getQuadrupoleMatrixElement",
            "radialWavefunction",
            alkali[1],
        ),
        (
            "Strontium88",
            "dipoleME",
            "getRadialMatrixElement",
            "_getRadialDipoleSemiClassical",
            divalent[0],
        ),
        (
            "Strontium88",
            "quadrupoleME",
            "getQuadrupoleMatrixElement",
            "_getRadialQuadrupoleSemiClassical",
            divalent[1],
        ),
    ):
        first, second = getattr(arc, name)(), getattr(arc, name)()
        first.conn.execute("DELETE FROM %s" % table)
        first.conn.commit()
        original = getattr(first, calculate)

        def storeFirst(*args, **kwargs):
            getattr(second, method)(*states)
            return original(*args, **kwargs)

        setattr(first, calculate, storeFirst)
        value = getattr(first, method)(*states)
        rows = first.conn.execute("SELECT * FROM %s" % table).fetchall()
        assert [row[-1] for row in rows] == [value]


@pytest.mark.parametrize(
    "scenario",
    [
        _checkUnchangedStartChangesNothing,
        _checkChangedCSVIsRebuilt,
        _checkChangedTableIsRestored,
        _checkFailedRebuildKeepsOldTable,
        _checkMissingFileGivesEmptyTable,
        _checkCalculatedValuesAreKept,
        _checkSkippedStartKeepsEnergyLevels,
        _checkChangedEnergyLevelsAreStored,
        _checkReadersDuringRebuild,
        _checkMatrixElementTablesAreCreatedLocked,
        _checkSameElementStoredByAnotherProcess,
    ],
)
def testReferenceTables(scenario):
    _runInProcesses((scenario,))


def _setUpDataFolder():
    import arc  # noqa: F401


def _checkDataFolder(barrier=None):
    """Imports ARC, which must leave a complete copy of its data files."""
    # import the slow dependencies first, so that all processes reach the copy
    # at the same time
    import lmfit  # noqa: F401
    import matplotlib.pyplot  # noqa: F401
    import scipy.optimize  # noqa: F401

    if barrier is not None:
        barrier.wait(timeout=60)
    import arc

    source = os.path.join(os.path.dirname(arc.__file__), "data")
    for folder in ("", "refractive_index_data"):
        for name in os.listdir(os.path.join(source, folder)):
            path = os.path.join(source, folder, name)
            if os.path.isfile(path):
                copy = os.path.join(arc.AlkaliAtom.dataFolder, folder, name)
                assert os.path.getsize(copy) == os.path.getsize(path), name


def testProcessesStartingWithoutDataFolder():
    barrier = _barrier(8)
    _runInProcesses(*[(_checkDataFolder, barrier)] * 8)


@pytest.mark.parametrize("version", ["", "12"])
def testDataFolderIsCompletedAfterInterruption(tmp_path, version):
    """The version file is empty or old, and one of the files is incomplete."""
    folder = tmp_path / ".arc-data"
    (folder / "refractive_index_data").mkdir(parents=True)
    (folder / "version.txt").write_text(version)
    (folder / "rubidium_literature_dme.csv").write_text("n1;l1")
    _runInProcesses((_checkDataFolder,))


def _interruptCopy():
    import shutil

    copyfile = shutil.copyfile
    copied = []

    def copySomeFiles(*args, **kwargs):
        if len(copied) == 5:
            raise KeyboardInterrupt
        copied.append(copyfile(*args, **kwargs))

    shutil.copyfile = copySomeFiles
    with pytest.raises(KeyboardInterrupt):
        import arc  # noqa: F401


def testInterruptedCopyLeavesNoVersion(tmp_path):
    """Otherwise the version that wrote the file would not copy again."""
    folder = tmp_path / ".arc-data"
    folder.mkdir()
    (folder / "version.txt").write_text("12")
    _runInProcesses((_interruptCopy,))
    assert not (folder / "version.txt").exists()


def _startAtom(barrier, atomName):
    import arc

    barrier.wait(timeout=60)
    getattr(arc, atomName)()


@pytest.mark.parametrize("atomName", ["Rubidium87", "Strontium88"])
def testProcessesStartingOnNewDatabase(atomName):
    _runInProcesses((_setUpDataFolder,))

    barrier = _barrier(5)
    _runInProcesses(*[(_startAtom, barrier, atomName)] * 5)
