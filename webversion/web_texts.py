"""Texts of the program for the browser version: it has one field solver, the built-in one, so tooltips, messages and the
handbook do not speak of FEMM. ``pack.py`` sends every file of the program through :func:`clean`; the program itself keeps
its texts (the desktop version offers FEMM as a second solver).

Changed are the texts only: in Python files the string literals, in the help the running text. Names of the scripting
interface and of the source (``set_femm``, ``FemmModel``, ``femm_window``) stay, scripts and project files need them. The
license texts stay as well (``KEEP``); the disclaimer loses only its statements on FEMM and NGSolve (``DISCLAIMER_EN``, ``DISCLAIMER_DE``). :func:`left` lists what still names FEMM; ``pack.py`` stops then."""
import html, io, json, re, textwrap, tokenize

KEEP = ("LICENSE", "NOTICE", "/femm/locate.py", ".dll", ".pyd")
ENV = re.compile(r"\b[A-Z_]*FEMM_[A-Z]+\b|FEMM_is1")  # names of settings, not texts
_S = r"(?:\s|&nbsp;|&#8239;|\"\s*\n\s*\")+"  # the last one: a text written as several literals


def _rules(text):
    """Lines "old => new": a space matches any white space (line ends too), a leading ~ marks a regular expression."""
    out = []
    for line in text.strip().splitlines():
        if line.strip():
            old, new = line.split(" => ") if " => " in line else (line.removesuffix(" =>"), "")
            rx = old[1:].replace(" ", _S) if old[0] == "~" else _S.join(re.escape(w) for w in old.split(" "))
            out.append((re.compile(rx), new if old[0] == "~" else new.replace("\\", r"\\")))
    return out


# whole passages of the handbook (from … to …) that describe the installation or the choice of the solver
PASSAGES = [
    ("handbook/010", r"<p>The field solver is FEMM.*?therefore computed",
     "<p>The field solver is TorqueForge's own 2D finite-element solver for magnetostatic fields. All rotations are computed"),
    ("handbuch/010", r"<p>Der Feldlöser ist FEMM.*?werden deshalb",
     "<p>Der Feldlöser ist der eigene 2D-Finite-Elemente-Löser von TorqueForge für magnetostatische Felder. Alle Rotationen werden"),
    ("handbook/010", r"<p><b>Windows installer\.</b>.*?(?=<p>Dependencies)",
     "<p><b>Browser version.</b>  TorqueForge runs entirely in the browser: nothing is installed, and the computation takes\n"
     "place on this computer.</p>\n"),
    ("handbuch/010", r"<p><b>Windows-Installer\.</b>.*?(?=<p>Abhängigkeiten)",
     "<p><b>Browser-Version.</b>  TorqueForge läuft vollständig im Browser: Es wird nichts installiert, und gerechnet wird auf\n"
     "diesem Rechner.</p>\n"),
    ("handbook/010", r"<p>Dependencies.*?</p>\s*", ""),
    ("handbuch/010", r"<p>Abhängigkeiten.*?</p>\s*", ""),
    ("handbook/080", r"<p>FEMM › <b class=\"ui\">Field solver</b>.*?<p>It solves(.*?)excitation\. FEMM stops.*?</p>",
     r"<p>The 2D field problems are solved by TorqueForge's own solver, which works in parallel on the threads of the browser.</p>"
     "\n" r"<p>It solves\1excitation.</p>"),
    ("handbuch/080", r"<p>FEMM › <b class=\"ui\">Field solver</b>.*?<p>Er löst(.*?)Erregung liegt\. FEMM bricht.*?</p>",
     r"<p>Die 2D-Feldprobleme löst der eigene Löser von TorqueForge, der parallel auf den Threads des Browsers arbeitet.</p>"
     "\n" r"<p>Er löst\1Erregung liegt.</p>"),
    ("handbook/020", r"<tr><td><code class=\"file\">femm/locate\.py</code></td>.*?</tr>", ""),
    ("handbuch/020", r"<tr><td><code class=\"file\">femm/locate\.py</code></td>.*?</tr>", ""),
    ("api/010", r"The built-in field solver needs nothing else; FEMM(?:\s|&nbsp;)5 must.*?folder\)\.", "The field solver is built in."),
    ("api/010", r"\s*FEMM(?:\s|&nbsp;)5 is needed only for.*?as in the program\.", ""),
    ("api/010", r"<tr><td><code>pyfemm_qt-&lt;version&gt;-py3-none-any\.whl</code></td><td>FEMM's Python interface</td></tr>", ""),
    ("api/010", r" &quot;C:\\Program Files\\TorqueForge 3D\\wheels\\pyfemm_qt-0\.1\.0-py3-none-any\.whl&quot;", ""),
    ("api/010", r"FEMM not installed or a solver problem", "a problem of the solver"),
    ("3d/60", r"the <b class=\"ui\">Stator</b>.{0,40}form, the slot width.*?of the coil layer\.|the slot width.{0,60}hovered – its dimension on the unrolled.*?of the coil layer\.", "on the right the 3D model."),
    ("3d/90", r"\s*FEMM(?:\s|&nbsp;)5 is needed only to regenerate the 2D reference data\.", ""),
]

EN = _rules(r"""
~FEMM has no structural solver\. TorqueForge therefore uses FEMM only to <i>mesh</i> the rotor and solves the elasticity problem itself => TorqueForge meshes the rotor with the mesher of the field solver and solves the elasticity problem with its own structural solver
analyses them with 2D finite elements in FEMM 5 => analyses them with 2D finite elements
~(?s)own solver – the same mesh.{100,900}?in separate processes\. => own solver.
~(?s)FEMM \{what\} \(port \{port\}, FEMM folder: .*?by hand\. => The field solver does not start ({e}). Reload the page.
~(?s) · FEMM 5(?= ·|</p>) => 
~(<br/?>)?<code>"femm"</code> – FEMM 5 => 
~(<br/?>)?<code>&quot;femm&quot;</code> – FEMM 5 => 
"FEMM 5" => "TorqueForge (built in)"
~<b>FEMM 5 model</b> => <b>2D finite-element model</b>
FEMM 5 model => 2D finite-element model
its library tfcore.dll is missing, or the processor has no AVX2 => it could not be loaded
its library tfcore.dll is missing, or the processor has no AVX2), => it could not be loaded),
~(?s)\\n\\n(?:"\s*")?To solve with FEMM 5 .*?then restart TorqueForge\. =>  Reload the page.
FEMM time => solver time
~FEMM chooses the sizes itself => the mesher chooses the sizes itself
~, FEMM; => , 2D field solution;
~\bFEMM: A => Analysis: A
Torque of the winding's field solution (check against FEMM) => Torque of the winding's field solution (check against the analysis)
From FEMM the positions => From the analysis the positions
flux maps or FEMM at the peak => flux maps, or re-solved at the peak
flux maps or re-solved FEMM => flux maps or re-solved
<b>FEMM</b>: A<sub>z</sub> => <b>Analysis</b>: A<sub>z</sub>
FEMM solutions – no further FEMM steps => field solutions – no extra solutions
a FEMM heat-flow mesh => a 2D heat-flow mesh
no FEMM element lies => no element lies
 mm off FEMM's =>  mm off the outline in the analysis
the FE model stays that of FEMM => the FE model stays that of the analysis
the field outside the slot stays that of FEMM => the field outside the slot stays that of the analysis
what FEMM solved => what was solved
2.5D FEMM slices => 2.5D slices
~parallel FEMM pool => parallel solver pool
between FEMM and 3D => between the 2D model and 3D
sent to FEMM => sent to the field solver
~3D ↔ FEMM into FEMM 2D ↔ NGSolve 2D => 3D ↔ 2D into field solver 2D ↔ NGSolve 2D
(multi-slice FEMM) => (multi-slice model)
FEMM's <code>magdir</code> => the angle of the magnetisation
FEMM's magdir, => the magnetisation direction,
Das FEMM-Modell => Das 2D-Feldmodell
FEMM solves in the background => solves in the background
~FEMM(</b>)? air-gap torque => Air-gap torque
sector mesh via FEMM => sector mesh from the mesher
2.5D FEMM => 2.5D
FEMM hidden => solver hidden
~without FEMM(?= smoothing) => without
FEMM on a grid => 2D field solutions on a grid
FEMM: field strength => 2D field solutions: field strength
FEMM: {len(results)} => 2D: {len(results)}
FEMM nodes => mesh nodes
FEMM node indices => mesh node indices
FEMM's nodes => the mesh nodes
FEMM edges => mesh edges
FEMM's</b> => the analysis's</b>
FEMM real rotors => real rotors
Choose FEMM 5 as the field solver (Solver tab). => Reload the page.
Choose FEMM 5 as the field solver (FEMM tab). => Reload the page.
~\n\nTo solve with FEMM 5 .*?then restart TorqueForge\. => 
, and FEMM 5 is not installed => 
try starting femm_gui.exe in that folder by hand => reload the page
A firewall or virus scanner may block FEMM's local TCP connection (127.0.0.1) or the FEMM program itself, or FEMM crashes when it starts => The field solver does not start
pyfemm-qt (FEMM's Python interface) => Python interface
Third-party software (FEMM, Python => Third-party software (Python
FEMM 5: not found (a separate program with its own installer and license) => Field solver: TorqueForge (built in)
FEMM is Running => Analysis Is Running
FEMM Does Not Answer => Solver Does Not Answer
A FEMM analysis => An analysis
a FEMM process ended => a solver process ended
of TorqueForge now? The results of this run are lost; other FEMM windows are not touched. => now? The results of this run are lost.
Connection to FEMM lost => Connection to the field solver lost
Not connected to FEMM => Not connected to the field solver
Starting FEMM… => Starting the field solver…
FEMM returns: => The field solver returns:
the FEMM files => the model files
Independent of FEMM's mesh and positions => Independent of the mesh and the positions of the analysis
independent of FEMM's mesh and positions => independent of the mesh and the positions of the analysis
FEMM's Python interface => Python interface
FEMM without mo_getalla => older project
<b>FEMM automatic</b>: FEMM chooses => <b>Automatic</b>: the mesher chooses
FEMM automatic => Automatic
leaves the sizes to FEMM => leaves the sizes to the mesher
sizes chosen by FEMM => sizes chosen by the mesher
FEMM settings › rotor start angle => Solver › rotor start angle
and FEMM settings => and mesh settings
FEMM setting => mesh setting
of the FEMM / Operating Point tabs => of the Solver / Operating Point tabs
FEMM tab => Solver tab
~FEMM(</b>)? › => Solver\1 ›
~(Operating Point|Calibration)( and|,) FEMM( steps| and Display|, Display) => \1\2 Solver\3
Calibration/FEMM, => Calibration/Solver,
FEMM and Display are settings => Solver and Display are settings
winding, FEMM, analyses => winding, mesh, analyses
parallel processes under FEMM, => parallel processes under Solver,
Choose the analyses and start the FEMM run => Choose the analyses and start the run
Model extent, mesh and solver of the FEMM runs => Model extent and mesh
Rotor position and FEMM => Rotor position and mesh
Run the ticked analyses with FEMM ( => Run the ticked analyses (
Inputs changed while FEMM is running => Inputs changed while the analysis is running
Inputs changed while FEMM was running => Inputs changed while the analysis was running
FEMM window => solver window
FEMM model settings => field model settings
no further FEMM steps => no further field solutions
No further FEMM steps => No further field solutions
the 2D FEMM model => the 2D model
2D FEMM => 2D
~FEMM[- ]2D => 2D
, FEMM solutions => , field solutions
FEMM-independent => solver-independent
FEMM-only => 2D-only
FEMM solutions => field solutions
FEMM solution => field solution
FEMM field solution => field solution
~[Aa]ll FEMM analyses => all field analyses
All selected FEMM analyses => All selected field analyses
FEMM raw data => raw data
FEMM result block => field results
FEMM results => field results
~FEMM result\b => field result
~FEMM runs? time => solver run time
FEMM run time => solver run time
~the FEMM runs => the field runs
~FEMM runs hidden => the solver runs hidden
FEMM runs => field runs
FEMM run => field run
FEMM analyses => field analyses
FEMM model files => model files
~an own FEMM model => an own 2D model
FEMM models => 2D models
FEMM model => 2D model
FEMM data => field data
FEMM fields => solved fields
FEMM field => field
FEMM slices => 2D slices
the slices FEMM solved => the solved slices
FEMM problems => 2D problems
FEMM problem => 2D problem
FEMM elements => finite elements
FEMM element values => element values
~2\.5D \(FEMM\) => 2.5D
~slices\\n\(FEMM\) => slices\\n(2D)
2.5D (FEMM slices) => 2.5D (slices)
~2\.5D – FEMM, => 2.5D –
~FEMM 2\.5D => 2.5D
"slices" (FEMM 2.5D) => "slices" (2.5D)
2.5D FEMM slices => 2.5D slices
FEMM heat-flow mesh => 2D heat-flow mesh
~FE \(FEMM mesh\) => FE (2D mesh)
on FEMM's mesh => on the 2D mesh
FEMM's heat-flow solution => the reference solution
FEMM mesh sizes => mesh sizes
FEMM mesh => 2D mesh
FEMM sizes => mesh sizes
FEMM seed points => seed points
FEMM block label => block label
FEMM coil blocks => coil blocks
FEMM sketch => 2D sketch
FEMM group => group
FEMM torque => FE torque
FEMM jobs => jobs
FEMM maps => computed maps
FEMM flux maps => computed flux maps
FEMM rotations => rotations
FEMM rotation => rotation
FEMM points => solved points
FEMM grid => current grid
FEMM reference => reference
FEMM loss map => loss map
FEMM steel => steel of the model
FEMM session => solver session
FEMM sessions => solver sessions
FEMM sign convention => sign convention
FEMM smoothing => smoothing
FEMM precision => solver precision
FEMM tests => field tests
FEMM characteristics => characteristics
FEMM ampere-turns => ampere-turns of the model
FEMM current density => current density
FEMM lamination => lamination
FEMM library => material library
FEMM materials => 2D materials
FEMM formula => formula
FEMM B–H => B–H
FEMM settings => mesh settings
~Parallel FEMM => Parallel solver
FEMM instances => solver instances
FEMM instance => solver instance
FEMM processes => solver processes
FEMM process => solver process
FEMM's special element => a special element
FEMM's own plots => usual field plots
the FEMM ended => the solver ended
Materials in FEMM => Materials in the field model
FEMM's material library => the material library
FEMM's air-gap element => the air-gap element
The air-gap element (AGE) of FEMM => The air-gap element (AGE)
FEMM's element values => the element values
of FEMM's solver (the precision of its problem definition, mi_probdef) => of the solver
FEMM's convergence criterion => the solver's convergence criterion
FEMM's mesher => The mesher
FEMM's magdir => the magnetisation direction
FEMM has no structural solver. TorqueForge therefore uses FEMM only to mesh the rotor and solves the elasticity problem itself => TorqueForge meshes the rotor with the mesher of the field solver and solves the elasticity problem with its own structural solver
FEMM thereby creates => the mesher thereby creates
FEMM solves a trivial field problem only so that => A trivial field problem is solved only so that
FEMM only meshes the rotor; the elasticity problem is solved by TorqueForge. => The rotor is meshed like the field model.
~<b>FEMM</b>:(?= A<sub>) => <b>Analysis</b>:
From FEMM the positions => From the analysis the positions
~From FEMM: => From the analysis:
~from FEMM(?=[;,. ]|$) => from the field solution
without FEMM => without a field solution
Without FEMM => Without a field solution
needs no FEMM, => needs no field solution,
With FEMM as the source => With the analysis as the source
With FEMM => With the field solver
~as in FEMM => as in the 2D model
vs. FEMM => vs. field solution
vs FEMM => vs the 2D field solution
against FEMM => against the field solution
formula or from FEMM => formula or from the field solution
FEMM done => Analyses done
3D ↔ FEMM into FEMM 2D ↔ NGSolve 2D => 3D ↔ 2D into field solver 2D ↔ NGSolve 2D
~T_FEMM => T_FE
~<i>FEMM</i> => <i>FE</i>
is FEMM on unrolled rings => is planar on unrolled rings
FEMM on unrolled rings => planar on unrolled rings
multi-slice model in FEMM => multi-slice model
(FEMM, => (2D field solution,
 (FEMM) => 
~\(FEMM\) => (2D)
~solved with FEMM\b => solved
with FEMM: => with the field solver:
~done with FEMM => done in 2D
slices with FEMM => slices
~re-solved with FEMM => re-solved
FEMM or own field run => field of the analysis or own field run
in FEMM => in the field solver
to FEMM => to the field solver
; FEMM is not used. => .
 FEMM fields =>  solved fields
""")
EN_FALL = _rules(r"""
FEMM's => the field solver's
~FEMM \d => the field solver
FEMM => the field solver
""")

DE = _rules(r"""
~FEMM besitzt keinen Strukturlöser\. TorqueForge nutzt FEMM deshalb nur zum <i>Vernetzen</i> des Rotors und löst das Elastizitätsproblem selbst => TorqueForge vernetzt den Rotor mit dem Netzgenerator des Feldlösers und löst das Elastizitätsproblem mit einem eigenen Strukturlöser
~<b>FEMM-5-Modells</b> => <b>2D-Feldmodells</b>
~, bevor FEMM gestartet wird => , bevor der Feldlöser startet
~das zweidimensionale, magnetostatische FEMM-Modell => das zweidimensionale, magnetostatische Feldmodell
~Calibration, FEMM und Display => Calibration, Solver und Display
~Operating-Point- und FEMM-Schritt => Operating-Point- und Solver-Schritt
~Calibration/FEMM => Calibration/Solver
~unter FEMM Modell => unter Solver Modell
~unter <b class="ui">FEMM</b> => unter <b class="ui">Solver</b>
~FEMM › => Solver ›
~Show FEMM window => Show solver window
~Parallel FEMM processes => Parallel solver processes
~FEMM-Tabs => Solver-Tabs
~, FEMM; => , 2D-Feldlösung;
~, FEMM verborgen => , Löser verborgen
~innerhalb 0,8 % von FEMM => innerhalb 0,8 % der Feldlösung
~(<b[^>]*>)Mit FEMM</b> => \1Mit dem Feldlöser</b>
~FEMM: Feldstärke => 2D-Feldlösungen: Feldstärke
~FEMM chooses the sizes itself => the mesher chooses the sizes itself
~FEMM-Fenster => Löser-Fenster
~FEMM-Modelleinstellungen => Einstellungen des Feldmodells
~FEMM-Einstellungen => Solver-Einstellungen
~FEMM-Modelldateien => Modelldateien
~FEMM-Modell => 2D-Feldmodell
~FEMM-2D-Magnetostatikmodell => 2D-Magnetostatikmodell
~FEMM 2D => 2D
~FEMM-Blocklabel => Blocklabel
~FEMM-Spulenblöcken => Spulenblöcken
~FEMM-Schnitte => 2D-Schnitte
~FEMM-Netz => 2D-Netz
~FEMM-Rohdaten => Rohdaten
~FEMM-Daten => Felddaten
~FEMM-Felds => Felds
~FEMM-Felder => gelösten Felder
~FEMM-Feldlösung => Feldlösung
~FEMM-Lösung => Feldlösung
~FEMM-L(ä|au)uf => Feldl\1uf
~FEMM-Lauf => Feldlauf
~FEMM-Schritte => Feldlösungen
~FEMM-Ergebnis => Feldergebnis
~FEMM-Analysen => Feldanalysen
~FEMM-Punkte? => gelöste Punkte
~FEMM-Drehmoment => FE-Drehmoment
~FEMM-Moment => FE-Moment
~FEMM-Flusskennfeldern => berechneten Flusskennfeldern
~FEMM-Kennfeldern => berechneten Kennfeldern
~FEMM-Kennlinien => Kennlinien
~FEMM-Rotation => Rotation
~FEMM-Jobs => Jobs
~FEMM-Gitter => Stromgitter
~FEMM-Referenz => Referenz
~FEMM-Stahls => Stahls im Modell
~FEMM-Verlustkennfeld => Verlustkennfeld
~FEMM-Sitzung => Löser-Sitzung
~FEMM-Instanzen => Löser-Instanzen
~FEMM-Glättung => Glättung
~FEMM-Vorzeichenkonvention => Vorzeichenkonvention
~FEMM-unabhängig => löserunabhängig
~FEMM-Tests => Feldtests
~Materialien in FEMM => Materialien im Feldmodell
~Unabhängig von FEMMs Netz und Lagen => Unabhängig von Netz und Lagen der Analyse
~FEMMs <i>A => Das <i>A
~aus FEMMs Elementwerten => aus den Elementwerten
~FEMM besitzt keinen Strukturlöser\. TorqueForge nutzt FEMM deshalb nur zum Vernetzen des Rotors und löst das Elastizitätsproblem selbst => TorqueForge vernetzt den Rotor mit dem Netzgenerator des Feldlösers und löst das Elastizitätsproblem mit einem eigenen Strukturlöser
~FEMM erzeugt dadurch => der Netzgenerator erzeugt dadurch
~FEMM löst ein triviales Feldproblem nur => Ein triviales Feldproblem wird nur gelöst
~Sektornetz über FEMM => Sektornetz über den Netzgenerator
~Mit FEMM als Quelle => Mit der Analyse als Quelle
~Aus FEMM: => Aus der Analyse:
~Ohne FEMM => Ohne Feldlösung
~ohne FEMM => ohne Feldlösung
~braucht kein FEMM => braucht keine Feldlösung
~aus FEMM => aus der Feldlösung
~gegen FEMM => gegen die Feldlösung
~die mit FEMM gelöste => die gelöste
~jedes Punkts mit FEMM => jedes Punkts
~wird mit FEMM nachgelöst => wird nachgelöst
~gelöst wird mit FEMM wie => gelöst wird in 2D wie
~2\.5D-Schnitte mit FEMM => 2.5D-Schnitte
~wie in FEMM => wie im Feldmodell
~wurde in FEMM geprüft => wurde mit dem Feldlöser geprüft
~(?<=>)FEMM oder eigener => Feld der Analyse oder eigener
~(?<=>)FEMM auf einem Gitter => 2D-Feldlösungen auf einem Gitter
~die Schrittweite FEMM => die Schrittweite
~FEMM done => Analyses done
~FEMM automatic => Automatic
~selected FEMM analyses => selected field analyses
~analysis' FEMM solutions => analysis' field solutions
~confirmed by a FEMM => confirmed by a field
~\(FEMM, => (2D-Feldlösung,
~ \(FEMM\) => 
~<i>FEMM</i> => <i>FE</i>
~liefert FEMM\b => liefert der Feldlöser
~bevor FEMM => bevor der Feldlöser
~(für|durch) FEMM => \1 den Feldlöser
~(mit|von) FEMM => \1 dem Feldlöser
~, das FEMM liefert => , das der Feldlöser liefert
~, FEMM prägt => , der Feldlöser prägt
""")
DE_FALL = _rules(r"""
FEMM => Der Feldlöser
""")

# a word at the start of a sentence, a paragraph or a text of its own
_START = re.compile(r"(?:^|[.!?]\s|^[rf]*[\"']|<(?:p|li|td|dd|dt|h\d|title)\b[^>]*>(?:[\dA-Z][\d.]*(?:&nbsp;)+)?)$")


def _text(s, lang):
    for rx, new in (*DE, *EN, *DE_FALL) if lang == "de" else (*EN, *EN_FALL):
        def put(m):
            t = m.expand(new)
            if m[0].startswith("FEMM") and _START.search(s[max(0, m.start() - 90):m.start()]):
                t = t[:1].upper() + t[1:]
            return t

        s = rx.sub(put, s)
    return s


def _html(path, s):
    for where, rx, new in PASSAGES:
        if where in path:
            s, n = re.subn(rx.replace(" ", _S), new, s, flags=re.S)
            if not n:
                raise SystemExit(f"web_texts: passage not found in {path}: {rx[:70]}")
    s = re.sub(r"(&nbsp;|<title>)FEMM(</h\d>|</title>)", r"\1Mesh\2", s)
    s = re.sub(r"(<tr><td>)FEMM(</td><td>[^<]*?), (?:solver|Löser), FEMM[ -](?:window|Fenster)", r"\1Mesh\2", s)
    s = re.sub(r"((?:under|unter)\s+<b>)FEMM</b>", r"\1Mesh</b>", s)
    s = re.sub(r"(<dt>\s*<b[^>]*>|<b class=\"ui\">)FEMM</b>", r"\1Mesh</b>", s)           # the settings page
    s = re.sub(r"(<b class=\"ui\">Field of A and B</b></td><td>)FEMM", lambda m: m[1] + ("Analyse" if "handbuch" in path else "analysis"), s)
    s = re.sub(r"(<code>femm</code></td><td>)FEMM", r"\1Mesh", s)
    s = re.sub(r"(<code class=\"file\">)femm/", r"\1", s)                                  # files of the source
    return s


def _strings(s):
    """The texts of a Python file as (start, end): neighbouring literals together, without docstrings."""
    at = [0]
    for line in s.splitlines(keepends=True):
        at.append(at[-1] + len(line))
    run, depth, after = None, 0, True
    for t in tokenize.generate_tokens(io.StringIO(s).readline):
        a, b = (at[r - 1] + c for r, c in (t.start, t.end)) if t.end[0] < len(at) else (len(s), len(s))
        if t.type == tokenize.FSTRING_START:
            depth += 1
        if t.type == tokenize.STRING or depth:
            run = [a if run is None else run[0], b, run[2] if run else after]
        elif t.type != tokenize.NL and run:
            if not (run[2] and s[run[0]:run[1]].lstrip("rf").startswith('"""')):
                yield run[0], run[1]
            run = None
        if t.type == tokenize.FSTRING_END:
            depth -= 1
        if t.type not in (tokenize.NL, tokenize.COMMENT):
            after = t.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)


def _python(path, s):
    """The string literals only; comments, docstrings and names stay as they are."""
    for a, b in reversed(list(_strings(s))):
        old = s[a:b]
        if "FEMM" in old and "FEMM_is1" not in old and not ENV.fullmatch(old.strip("rf\"'")):
            new = re.sub(r"^([rf]*[\"'])FEMM([\"'])$", r"\1Mesh\2", old)
            s = s[:a] + (new if new != old else _text(old, "en")) + s[b:]
    return s


DISCLAIMER_EN = [  # the browser has no FEMM and no 3D field solutions (NGSolve): these places of the program's disclaimer, nothing else
    ("the built-in field solver or the separate program FEMM (", "the built-in field solver ("),
    (r"FEMM 5, which can be chosen as the 2D field solver, is an independent program by David Meeker that is not part of "
     r"the Software and is licensed under its own terms. Licensor has no control over FEMM, the operating system",
     "Licensor has no control over the operating system"),
    ("for axial- and transverse-flux machines (TorqueForge 3D) also 2.5D slices and three-dimensional magnetostatic finite element analysis;",
     "for axial-flux machines also 2.5D slices;"),
    ("under their own licenses, among others NGSolve / Netgen for the 3D finite element analysis (TorqueForge 3D).", "under their own licenses."),
]
DISCLAIMER_DE = [  # the same places of the German text
    ("mit dem eingebauten Feldlöser oder dem eigenständigen Programm FEMM (", "mit dem eingebauten Feldlöser ("),
    ("FEMM 5, das als 2D-Feldlöser gewählt werden kann, ist ein eigenständiges Programm von David Meeker, das nicht Teil der "
     "Software ist und unter eigenen Bedingungen lizenziert wird. Der Lizenzgeber hat keinen Einfluss auf FEMM, das Betriebssystem",
     "Der Lizenzgeber hat keinen Einfluss auf das Betriebssystem"),
    ("für Axial- und Transversalflussmaschinen (TorqueForge 3D) auch 2,5D-Schnitte und dreidimensionale magnetostatische "
     "Finite-Elemente-Analyse;", "für Axialflussmaschinen auch 2,5D-Schnitte;"),
    ("unter deren eigenen Lizenzen, unter anderem NGSolve / Netgen für die 3D-Finite-Elemente-Analyse (TorqueForge 3D).",
     "unter deren eigenen Lizenzen."),
]


def disclaimer(s, places=DISCLAIMER_EN):
    """The program's disclaimer without FEMM; the paragraphs touched are set again to the width of the others."""
    parts = s.split("\n\n")
    for old, new in places:
        rx, hit = re.compile(r"\s+".join(map(re.escape, old.split()))), 0
        for i, p in enumerate(parts):
            if rx.search(p):
                hit += 1
                lines = rx.sub(lambda m: new, p).split("\n")
                k = next(j for j, line in enumerate(lines) if new.split()[0] in line and line.startswith("   "))
                k = max(j for j in range(k + 1) if j == 0 or not lines[j - 1].startswith("   ") or j == k)
                end = next((j for j in range(k, len(lines)) if re.match(r"   (?:These models|Diese Modelle|[a-z]\))", lines[j]) and j > k), len(lines))
                text = " ".join(line.strip() for line in lines[k:end])
                lines[k:end] = textwrap.wrap(text, 106, initial_indent="   ", subsequent_indent="   ", break_on_hyphens=False)
                parts[i] = "\n".join(lines)
        if hit != 1:
            raise SystemExit(f"web_texts: passage not found in the disclaimer: {old[:70]}")
    return "\n\n".join(parts)


def clean(path, data):
    if b"FEMM" not in data and b"femm/" not in data or any(k in path for k in KEEP):
        return data
    s = data.decode("utf-8")
    if path.endswith(("DISCLAIMER.txt", "DISCLAIMER_DE.txt")):
        return disclaimer(s.replace("\r\n", "\n"), DISCLAIMER_DE if path.endswith("_DE.txt") else DISCLAIMER_EN).encode("utf-8")
    if path.endswith(".py"):
        if "/results3d.py" in path:  # there the word stands for the field model of the plots
            s = s.replace('replace("FEMM solutions", f"{model} solutions").replace("FEMM", model)', 'replace("Field solutions", f"{model} solutions").replace("2D field", model)').replace('replace("FEMM", model)', 'replace("2D field", model)')
        if path.endswith("femm/plots.py"):
            s = s.replace('"FEMM (air gap)"', '"2D field (air gap)"')
        return _python(path, s).encode()
    lang = "de" if "handbuch" in path else "en"
    if path.endswith(".html"):
        return _text(_html(path, s), lang).encode()
    if path.endswith(".json"):
        def walk(v, lang):
            if isinstance(v, dict):
                de = "handbuch" in json.dumps({k: x for k, x in v.items() if isinstance(x, str)})
                return {k: walk(x, "de" if de else lang) for k, x in v.items()}
            if isinstance(v, list):
                de = any(isinstance(x, str) and x.startswith("handbuch") for x in v)
                return [walk(x, "de" if de else lang) for x in v]
            if v == "FEMM":
                return "Solver"
            return _text(re.sub(r"\bfemm/(?=\w+\.py)", "", v), lang) if isinstance(v, str) else v
        return json.dumps(walk(json.loads(s), "en"), ensure_ascii=False, indent=1 if "\n " in s[:200] else None).encode()
    return _text(s, "en").encode() if path.endswith(".md") else data


def search(data, page):
    """``search.json`` of the help: the text of the changed sections again from the changed pages (``page(name)``)."""
    entries = json.loads(data)
    for e in entries:
        if "FEMM" in e["title"] + e["text"] or "femm/" in e["text"]:
            body = page(f"{e['book']}/{e['file']}.html")
            piece = next(p for p in re.split(r'(?=<a name="[^"]+"></a><h[1-4])', body) if p.startswith(f'<a name="{e["id"]}"></a><h'))
            m = re.match(r'<a name="[^"]+"></a><h([1-4])[^>]*>(.*?)</h\1>', piece, re.S)
            e["title"], e["text"] = _plain(m[2]), _plain(piece[m.end():].split('<table class="nav')[0])[:4000]
    return json.dumps(entries, ensure_ascii=False).encode()


def _plain(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def left(path, data):
    """Texts that still name FEMM."""
    if any(k in path for k in KEEP) or not path.endswith((".py", ".html", ".json", ".md", ".txt", ".js")):
        return []
    s = data.decode("utf-8")
    if not path.endswith(".py"):
        return [s[max(0, m.start() - 60):m.end() + 40] for m in re.finditer("FEMM", s)]
    return [s[a:b] for a, b in _strings(s) if "FEMM" in ENV.sub("", s[a:b])]
